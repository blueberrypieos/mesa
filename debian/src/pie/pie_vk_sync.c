/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */

#include "pie_vk_sync.h"
#include "pie_wsi.h"
#include "pie_drm.h"
#include "util/os_time.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

struct pie_promise {
   IOSurfaceTimelineRef timeline;
   uint64_t value;
   bool queued;
   struct vk_device *device;
   uint64_t fail_after;
   bool ready;
   uint64_t batch;
};

struct pie_signal {
   IOSurfaceTimelineRef timeline;
   uint64_t value;
};

struct pie_failure {
   IOSurfaceTimelineRef timeline;
   uint64_t value;
};

struct pie_completion {
   struct pie_completion *next;
   void *session;
   struct vk_device *device;
   bool failed;
   uint32_t job_count, signal_count;
   IOSurfaceTimelineRef jobs[PIE_DRM_JOB_POINTS];
   uint64_t job_values[PIE_DRM_JOB_POINTS], job_ids[PIE_DRM_JOB_POINTS];
   struct pie_signal signals[];
};

enum pie_completion_state { COMPLETION_PENDING, COMPLETION_DONE, COMPLETION_FAILED };

static pthread_mutex_t promise_lock = PTHREAD_MUTEX_INITIALIZER;
static struct pie_promise *promises;
static uint32_t promise_count, promise_capacity;
static uint64_t promise_batch;
static struct pie_failure *failures;
static uint32_t failure_count, failure_capacity;
static struct pie_vk_sync *sync_handles;

static pthread_mutex_t completion_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t completion_added = PTHREAD_COND_INITIALIZER;
static pthread_cond_t completion_done = PTHREAD_COND_INITIALIZER;
static struct pie_completion *completions;
static IOSurfaceTimelineRef completion_wake;
static uint64_t completion_wake_value;
static struct pie_vk_sync_op *completion_ops;
static uint64_t completion_generation;
static bool completion_started;
static atomic_bool hooks_installed;

const VkBaseInStructure pie_wsi_import = {
   .sType = VK_STRUCTURE_TYPE_PIE_WSI_IMPORT_RESERVED,
};

static IOSurfaceTimelineRef
pie_timeline(struct vk_sync *sync)
{
   return ((struct pie_vk_sync *)sync)->timeline;
}

void
pie_vk_sync_track(struct vk_sync *sync)
{
   struct pie_vk_sync *handle = (struct pie_vk_sync *)sync;
   pthread_mutex_lock(&promise_lock);
   handle->next = sync_handles;
   sync_handles = handle;
   pthread_mutex_unlock(&promise_lock);
}

static void
fork_child(void)
{
   promise_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
   completion_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
   completion_added = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
   completion_done = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
   promises = NULL;
   promise_count = promise_capacity = 0;
   promise_batch = 0;
   failures = NULL;
   failure_count = failure_capacity = 0;
   completions = NULL;
   completion_wake = NULL;
   completion_wake_value = 0;
   completion_ops = NULL;
   completion_started = false;
   atomic_store(&hooks_installed, false);
}

static void
fork_prepare(void)
{
   pthread_mutex_lock(&completion_lock);
   pthread_mutex_lock(&promise_lock);
}

static void
fork_parent(void)
{
   pthread_mutex_unlock(&promise_lock);
   pthread_mutex_unlock(&completion_lock);
}

static void
publish_before_close(void)
{
   pie_vk_sync_publish();
}

static const struct pie_drm_fork_hooks sync_fork_hooks = {
   fork_prepare, fork_parent, fork_child,
};

static void
install_hooks(void)
{
   if (atomic_load(&hooks_installed))
      return;
   pie_drm_set_fork_hooks(&sync_fork_hooks);
   pie_drm_set_close_hook(publish_before_close);
   atomic_store(&hooks_installed, true);
}

static void
op_begin_locked(struct pie_vk_sync_op *op)
{
   op->generation = ++completion_generation;
   op->next = completion_ops;
   completion_ops = op;
}

static void
op_end_locked(struct pie_vk_sync_op *op)
{
   for (struct pie_vk_sync_op **link = &completion_ops; *link; link = &(*link)->next) {
      if (*link == op) {
         *link = op->next;
         break;
      }
   }
   pthread_cond_broadcast(&completion_done);
}

static bool
op_signals(const struct pie_vk_sync_op *op, struct vk_sync *const *fences, uint32_t count)
{
   for (uint32_t i = 0; i < op->signal_count; i++) {
      for (uint32_t j = 0; j < count; j++) {
         if (op->signals[i].sync == fences[j])
            return true;
      }
   }
   return false;
}

static bool
ops_before(uint64_t generation, struct vk_sync *const *fences, uint32_t count, bool finishing)
{
   for (struct pie_vk_sync_op *op = completion_ops; op; op = op->next) {
      if (op->generation > generation)
         continue;
      if (op->signals ? op_signals(op, fences, count) : finishing)
         return true;
   }
   return false;
}

void
pie_vk_sync_register_begin(struct pie_vk_sync_op *op, const struct vk_sync_signal *signals,
                           uint32_t count)
{
   install_hooks();
   op->signals = signals;
   op->signal_count = count;
   pthread_mutex_lock(&completion_lock);
   op_begin_locked(op);
   pthread_mutex_unlock(&completion_lock);
}

void
pie_vk_sync_register_end(struct pie_vk_sync_op *op)
{
   pthread_mutex_lock(&completion_lock);
   op_end_locked(op);
   pthread_mutex_unlock(&completion_lock);
}

static bool
promised_here(IOSurfaceTimelineRef timeline, uint64_t value, bool queued)
{
   IOSurfaceTimelineID id = IOSurfaceTimelineGetID(timeline);
   for (uint32_t i = 0; i < promise_count; i++) {
      if (((promises[i].queued == queued && promises[i].value >= value) ||
           (!queued && promises[i].fail_after && promises[i].fail_after >= value)) &&
          IOSurfaceTimelineGetID(promises[i].timeline) == id)
         return true;
   }
   return false;
}

static void
prune_failures_locked(IOSurfaceTimelineRef finished)
{
   for (uint32_t i = 0; i < failure_count;) {
      struct pie_failure *f = &failures[i];
      if ((finished && IOSurfaceTimelineGetID(f->timeline) == IOSurfaceTimelineGetID(finished)) ||
          IOSurfaceTimelineGetReachedValue(f->timeline) >= f->value) {
         CFRelease(f->timeline);
         *f = failures[--failure_count];
         continue;
      }
      i++;
   }
}

static void
prune_failures(void)
{
   pthread_mutex_lock(&promise_lock);
   prune_failures_locked(NULL);
   pthread_mutex_unlock(&promise_lock);
}

static bool
failure_pending_locked(IOSurfaceTimelineRef timeline, uint64_t value)
{
   IOSurfaceTimelineID id = IOSurfaceTimelineGetID(timeline);
   for (uint32_t i = 0; i < promise_count; i++) {
      const struct pie_promise *p = &promises[i];
      if (p->value < value && value <= p->fail_after && IOSurfaceTimelineGetID(p->timeline) == id)
         return true;
   }
   prune_failures_locked(NULL);
   for (uint32_t i = 0; i < failure_count; i++) {
      if (value <= failures[i].value && IOSurfaceTimelineGetID(failures[i].timeline) == id)
         return true;
   }
   return false;
}

static bool
tracked_locked(IOSurfaceTimelineID id)
{
   for (struct pie_vk_sync *handle = sync_handles; handle; handle = handle->next) {
      if (IOSurfaceTimelineGetID(handle->timeline) == id)
         return true;
   }
   return false;
}

static void
note_failure_locked(IOSurfaceTimelineRef timeline, uint64_t value)
{
   IOSurfaceTimelineID id = IOSurfaceTimelineGetID(timeline);
   if (IOSurfaceTimelineGetReachedValue(timeline) >= value || !tracked_locked(id))
      return;
   for (uint32_t i = 0; i < failure_count; i++) {
      if (IOSurfaceTimelineGetID(failures[i].timeline) == id) {
         failures[i].value = MAX2(failures[i].value, value);
         return;
      }
   }
   if (failure_count == failure_capacity) {
      uint32_t capacity = failure_capacity ? failure_capacity * 2 : 8;
      struct pie_failure *grown = capacity > failure_capacity ?
         realloc(failures, capacity * sizeof(*grown)) : NULL;
      if (!grown)
         return;
      failures = grown;
      failure_capacity = capacity;
   }
   failures[failure_count++] = (struct pie_failure) {
      (IOSurfaceTimelineRef)CFRetain(timeline), value,
   };
}

enum pie_reservation {
   PIE_RESERVED, PIE_RESERVE_SKIP, PIE_RESERVE_FAILED, PIE_RESERVE_UNSUPPORTED,
   PIE_RESERVE_LOST,
};

static enum pie_reservation
reserve_locked(struct vk_device *device, IOSurfaceTimelineRef timeline, uint64_t value)
{
   for (unsigned attempt = 1;; attempt += attempt < 64) {
      uint64_t reached, pending;
      if (IOSurfaceTimelinePIEGetValues(timeline, &reached, &pending, NULL) != KERN_SUCCESS)
         return PIE_RESERVE_FAILED;
      if (reached >= value)
         return IOSurfaceTimelineWait(timeline, value, 0, 0) == KERN_SUCCESS ?
                PIE_RESERVE_SKIP : PIE_RESERVE_FAILED;
      if (failure_pending_locked(timeline, value))
         return PIE_RESERVE_SKIP;
      kern_return_t kr = IOSurfaceTimelinePIEReserve(timeline, pending, reached, value);
      if (kr == kIOReturnUnsupported)
         return PIE_RESERVE_UNSUPPORTED;
      if (kr != kIOReturnBusy)
         return kr == KERN_SUCCESS ? PIE_RESERVED : PIE_RESERVE_FAILED;
      if (attempt < 64)
         continue;
      pthread_mutex_unlock(&promise_lock);
      kr = IOSurfaceTimelineWait(timeline, reached + 1, 0, 1000000ull);
      pthread_mutex_lock(&promise_lock);
      if (vk_device_is_lost_no_report(device) || pie_drm_device_error())
         return PIE_RESERVE_LOST;
      if (kr != KERN_SUCCESS && kr != kIOReturnTimeout && kr != kIOReturnAborted)
         return PIE_RESERVE_FAILED;
   }
}

static void
promise_mark_queued(IOSurfaceTimelineRef timeline, uint64_t value)
{
   pthread_mutex_lock(&promise_lock);
   for (uint32_t i = 0; i < promise_count; i++) {
      if (promises[i].timeline == timeline && promises[i].value == value &&
          !promises[i].queued) {
         promises[i].queued = true;
         break;
      }
   }
   pthread_mutex_unlock(&promise_lock);
}

static bool
resolve_point(IOSurfaceTimelineRef timeline, uint64_t value, bool succeeded)
{
   if (succeeded) {
      kern_return_t kr = IOSurfaceTimelineSignal(timeline, value);
      if (IOSurfaceTimelineWait(timeline, value, 0, 0) == KERN_SUCCESS)
         return true;
      fprintf(stderr, "Mesa PIE: IOSurfaceTimeline %u signal to %llu failed, result=%#x\n",
              IOSurfaceTimelineGetID(timeline), (unsigned long long)value, kr);
   }
   if (IOSurfaceTimelineFail(timeline, value) != KERN_SUCCESS) {
      fprintf(stderr, "Mesa PIE: IOSurfaceTimeline %u failure at %llu could not be recorded\n",
              IOSurfaceTimelineGetID(timeline), (unsigned long long)value);
      return false;
   }
   note_failure_locked(timeline, value);
   return !succeeded;
}

static bool
fail_locked(IOSurfaceTimelineRef timeline, uint64_t value)
{
   IOSurfaceTimelineID id = IOSurfaceTimelineGetID(timeline);
   struct pie_promise *before = NULL;
   for (uint32_t i = 0; i < promise_count; i++) {
      struct pie_promise *p = &promises[i];
      if (p->value < value && (!before || p->value > before->value) &&
          IOSurfaceTimelineGetID(p->timeline) == id)
         before = p;
   }
   if (!before)
      return resolve_point(timeline, value, false);
   if (value > before->fail_after) {
      before->fail_after = value;
      if (IOSurfaceTimelineAddPending(timeline, value) != KERN_SUCCESS)
         fprintf(stderr, "Mesa PIE: IOSurfaceTimeline %u deferred failure at %llu remains local\n",
                 id, (unsigned long long)value);
   }
   return true;
}

static bool
finish_promise_locked(uint32_t index, bool succeeded)
{
   struct pie_promise *p = &promises[index];
   IOSurfaceTimelineID id = IOSurfaceTimelineGetID(p->timeline);
   bool ok = true;
   if (succeeded && !vk_device_is_lost_no_report(p->device)) {
      p->ready = true;
      p->queued = true;
   } else {
      struct pie_promise cancelled = *p;
      *p = promises[--promise_count];
      ok = fail_locked(cancelled.timeline, cancelled.value);
      if (cancelled.fail_after && !fail_locked(cancelled.timeline, cancelled.fail_after))
         ok = false;
      CFRelease(cancelled.timeline);
   }

   for (;;) {
      struct pie_promise *first = NULL;
      for (uint32_t i = 0; i < promise_count; i++) {
         p = &promises[i];
         if ((!first || p->value < first->value) && IOSurfaceTimelineGetID(p->timeline) == id)
            first = p;
      }
      if (!first || !first->ready)
         return ok;
      struct pie_promise done = *first;
      *first = promises[--promise_count];
      bool publish = ok && !vk_device_is_lost_no_report(done.device);
      if (!resolve_point(done.timeline, done.value, publish) &&
          !vk_device_is_lost_no_report(done.device))
         ok = false;
      if (done.fail_after && !fail_locked(done.timeline, done.fail_after))
         ok = false;
      CFRelease(done.timeline);
   }
}

enum pie_resolution { PIE_SIGNAL, PIE_FAIL, PIE_RELEASE, PIE_REJECT };

static bool
finish_promise(IOSurfaceTimelineRef timeline, uint64_t value, enum pie_resolution action)
{
   bool ok = true;
   pthread_mutex_lock(&promise_lock);
   uint32_t i;
   for (i = 0; i < promise_count; i++) {
      if (promises[i].value == value && (action != PIE_RELEASE || !promises[i].queued) &&
          (promises[i].timeline == timeline ||
           (action == PIE_REJECT &&
            IOSurfaceTimelineGetID(promises[i].timeline) == IOSurfaceTimelineGetID(timeline))))
         break;
   }
   if (i < promise_count)
      ok = finish_promise_locked(i, action == PIE_SIGNAL);
   else if (action == PIE_REJECT)
      ok = fail_locked(timeline, value);
   prune_failures_locked(NULL);
   pthread_mutex_unlock(&promise_lock);
   return ok;
}

void
pie_vk_sync_fail(struct vk_sync *sync, uint64_t value)
{
   if (sync->type == &pie_vk_sync_type &&
       !finish_promise(pie_timeline(sync), value, PIE_REJECT))
      pie_drm_fail_current();
}

static VkResult
signal_state(struct vk_device *device)
{
   if (vk_device_is_lost_no_report(device))
      return VK_ERROR_DEVICE_LOST;
   if (pie_drm_device_error())
      return vk_device_set_lost(device, "GPU session failed or an IOSurfaceTimeline signal failed");
   return VK_SUCCESS;
}

static bool
grow_promises_locked(void)
{
   if (promise_count < promise_capacity)
      return true;
   uint32_t capacity = promise_capacity ? promise_capacity * 2 : 16;
   if (capacity <= promise_capacity || SIZE_MAX / capacity < sizeof(*promises))
      return false;
   struct pie_promise *grown = realloc(promises, capacity * sizeof(*grown));
   if (!grown)
      return false;
   promises = grown;
   promise_capacity = capacity;
   return true;
}

VkResult
pie_vk_sync_promise(struct vk_device *device, const struct vk_sync_signal *signals, uint32_t count)
{
   install_hooks();
   VkResult result = signal_state(device);
   if (result != VK_SUCCESS)
      goto fail;
   uint32_t needed = 0;
   for (uint32_t i = 0; i < count; i++)
      needed += signals[i].sync->type == &pie_vk_sync_type;
   if (!needed)
      return VK_SUCCESS;
   pthread_mutex_lock(&promise_lock);
   const uint64_t batch = ++promise_batch;
   for (uint32_t i = 0; i < count; i++) {
      if (signals[i].sync->type != &pie_vk_sync_type)
         continue;
      IOSurfaceTimelineRef timeline = pie_timeline(signals[i].sync);
      uint64_t value = signals[i].signal_value;
      enum pie_reservation reservation = reserve_locked(device, timeline, value);
      if (reservation == PIE_RESERVE_SKIP)
         continue;
      bool oom = reservation == PIE_RESERVED && !grow_promises_locked();
      if (reservation != PIE_RESERVED || oom) {
         bool ok = !oom || fail_locked(timeline, value);
         for (uint32_t j = 0; j < promise_count;) {
            if (promises[j].batch != batch) {
               j++;
               continue;
            }
            if (!finish_promise_locked(j, false))
               ok = false;
            j = 0;
         }
         pthread_mutex_unlock(&promise_lock);
         if (!ok)
            pie_drm_fail_current();
         if (oom) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
         if (reservation == PIE_RESERVE_LOST) {
            result = signal_state(device);
            return result != VK_SUCCESS ? result : VK_ERROR_DEVICE_LOST;
         }
         if (reservation == PIE_RESERVE_UNSUPPORTED)
            return vk_device_set_lost(device, "The loaded IOSurface kernel extension lacks timeline "
                                              "reservation; reboot to load pieosurface 4");
         result = vk_device_set_lost(device, "IOSurfaceTimeline pending point failed");
         goto fail;
      }
      promises[promise_count++] = (struct pie_promise) {
         .timeline = (IOSurfaceTimelineRef)CFRetain(timeline),
         .value = value,
         .device = device,
         .batch = batch,
      };
   }
   pthread_mutex_unlock(&promise_lock);
   return VK_SUCCESS;

fail:
   for (uint32_t i = 0; i < count; i++)
      pie_vk_sync_fail(signals[i].sync, signals[i].signal_value);
   return result;
}

static void
pie_vk_sync_release(struct vk_sync *sync, uint64_t value)
{
   if (!finish_promise(pie_timeline(sync), value, PIE_RELEASE))
      pie_drm_fail_current();
}

static struct vk_sync *
hold_sync(struct pie_vk_sync_refs *refs, struct vk_sync *sync)
{
   struct pie_vk_sync *held = &refs->syncs[refs->sync_count++];
   held->base = *sync;
   held->timeline = (IOSurfaceTimelineRef)CFRetain(pie_timeline(sync));
   return &held->base;
}

void
pie_vk_sync_hold(struct pie_vk_sync_refs *refs, struct vk_sync_wait *waits, uint32_t wait_count,
                 struct vk_sync_signal *signals, uint32_t signal_count)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      if (waits[i].sync->type == &pie_vk_sync_type)
         waits[i].sync = hold_sync(refs, waits[i].sync);
   }
   for (uint32_t i = 0; i < signal_count; i++) {
      if (signals[i].sync->type != &pie_vk_sync_type)
         continue;
      signals[i].sync = hold_sync(refs, signals[i].sync);
      refs->signals[refs->signal_count++] = signals[i];
   }
}

void
pie_vk_sync_drop(struct pie_vk_sync_refs *refs)
{
   for (uint32_t i = 0; i < refs->signal_count; i++)
      pie_vk_sync_release(refs->signals[i].sync, refs->signals[i].signal_value);
   for (uint32_t i = 0; i < refs->sync_count; i++)
      CFRelease(refs->syncs[i].timeline);
   refs->sync_count = refs->signal_count = 0;
}

static VkResult
wait_promises_queued(struct vk_device *device, uint32_t count,
                     const struct vk_sync_wait *waits, uint64_t deadline)
{
   for (uint32_t i = 0; i < count; i++) {
      IOSurfaceTimelineRef timeline = pie_timeline(waits[i].sync);
      const uint64_t value = waits[i].wait_value;
      for (;;) {
         pthread_mutex_lock(&promise_lock);
         bool blocked = promised_here(timeline, value, false) &&
                        !promised_here(timeline, value, true);
         pthread_mutex_unlock(&promise_lock);
         kern_return_t state = IOSurfaceTimelineWait(timeline, value, 0, 0);
         if (state == KERN_SUCCESS)
            break;
         if (state != kIOReturnTimeout)
            return vk_device_set_lost(device, "IOSurfaceTimeline input failed");
         if (!blocked)
            break;
         if (vk_device_is_lost_no_report(device) || pie_drm_device_error())
            return VK_ERROR_DEVICE_LOST;
         uint64_t now = os_time_get_nano();
         if (now >= deadline)
            return VK_TIMEOUT;
         kern_return_t kr = IOSurfaceTimelineWait(timeline, value, 0,
                                                  MIN2(deadline - now, 1000000ull));
         if (kr != KERN_SUCCESS && kr != kIOReturnTimeout)
            return vk_device_set_lost(device, "IOSurfaceTimeline wait failed");
      }
   }
   return VK_SUCCESS;
}

static enum pie_completion_state
completion_state(struct pie_completion *completion)
{
   if (pie_drm_session_status(completion->session))
      return COMPLETION_FAILED;
   if (vk_device_is_lost_no_report(completion->device))
      return COMPLETION_FAILED;
   for (uint32_t i = completion->job_count; i-- > 0;) {
      kern_return_t kr = IOSurfaceTimelineWait(completion->jobs[i],
                                               completion->job_values[i], 0, 0);
      if (kr == kIOReturnTimeout)
         continue;
      int status = kr == KERN_SUCCESS ?
         pie_drm_session_job_status(completion->session, completion->job_ids[i]) : EIO;
      if (status == EAGAIN)
         continue;
      if (status) {
         pie_drm_session_fail(completion->session);
         return COMPLETION_FAILED;
      }
      CFRelease(completion->jobs[i]);
      uint32_t last = --completion->job_count;
      completion->jobs[i] = completion->jobs[last];
      completion->job_values[i] = completion->job_values[last];
      completion->job_ids[i] = completion->job_ids[last];
   }
   if (completion->job_count)
      return COMPLETION_PENDING;
   return COMPLETION_DONE;
}

static void
completion_finish(struct pie_completion *completion, bool succeeded)
{
   for (uint32_t i = 0; i < completion->signal_count; i++) {
      struct pie_signal *signal = &completion->signals[i];
      if (!finish_promise(signal->timeline, signal->value, succeeded ? PIE_SIGNAL : PIE_FAIL) &&
          !vk_device_is_lost_no_report(completion->device)) {
         pie_drm_session_fail(completion->session);
         succeeded = false;
      }
      CFRelease(signal->timeline);
   }
   for (uint32_t i = 0; i < completion->job_count; i++)
      CFRelease(completion->jobs[i]);
   pie_drm_session_release(completion->session);
   free(completion);
}

static struct pie_completion *
take_completions(void)
{
   struct pie_completion *finished = NULL, **tail = &finished;
   for (struct pie_completion **link = &completions; *link;) {
      struct pie_completion *completion = *link;
      enum pie_completion_state state = completion_state(completion);
      if (state == COMPLETION_PENDING) {
         link = &completion->next;
         continue;
      }
      *link = completion->next;
      completion->next = NULL;
      completion->failed = state == COMPLETION_FAILED;
      *tail = completion;
      tail = &completion->next;
   }
   return finished;
}

static void
finish_completions(struct pie_completion *finished)
{
   while (finished) {
      struct pie_completion *next = finished->next;
      completion_finish(finished, !finished->failed);
      finished = next;
   }
}

static void
finish_batch_locked(struct pie_completion *finished)
{
   struct pie_vk_sync_op op = { 0 };
   op_begin_locked(&op);
   pthread_mutex_unlock(&completion_lock);
   finish_completions(finished);
   pthread_mutex_lock(&completion_lock);
   op_end_locked(&op);
}

static void
wait_for_ops_locked(struct vk_sync *const *fences, uint32_t count, bool finishing)
{
   const uint64_t generation = completion_generation;
   while (ops_before(generation, fences, count, finishing))
      pthread_cond_wait(&completion_done, &completion_lock);
}

void
pie_vk_sync_fail_device(struct vk_device *device)
{
   pthread_mutex_lock(&completion_lock);
   struct pie_completion *failed = NULL;
   for (struct pie_completion **link = &completions; *link;) {
      struct pie_completion *completion = *link;
      if (completion->device != device) {
         link = &completion->next;
         continue;
      }
      *link = completion->next;
      completion->failed = true;
      completion->next = failed;
      failed = completion;
   }
   if (failed)
      finish_batch_locked(failed);
   wait_for_ops_locked(NULL, 0, true);
   pthread_mutex_unlock(&completion_lock);

   bool ok = true;
   pthread_mutex_lock(&promise_lock);
   for (uint32_t i = 0; i < promise_count;) {
      if (promises[i].device != device) {
         i++;
         continue;
      }
      if (!finish_promise_locked(i, false))
         ok = false;
      i = 0;
   }
   pthread_mutex_unlock(&promise_lock);
   if (!ok && !vk_device_is_lost_no_report(device))
      pie_drm_fail_current();
}

static bool
waiting_for_job_status(void)
{
   for (struct pie_completion *completion = completions; completion;
        completion = completion->next) {
      const uint32_t last = completion->job_count - 1;
      if (IOSurfaceTimelineWait(completion->jobs[last], completion->job_values[last],
                                0, 0) != kIOReturnTimeout)
         return true;
   }
   return false;
}

static void
settle_locked(struct vk_sync *const *fences, uint32_t count, bool finishing)
{
   wait_for_ops_locked(fences, count, finishing);
   struct pie_completion *finished = take_completions();
   if (finished)
      finish_batch_locked(finished);
}

VkResult
pie_vk_sync_settle_fences(struct vk_device *device, struct vk_sync *const *fences, uint32_t count)
{
   pthread_mutex_lock(&completion_lock);
   settle_locked(fences, count, true);
   pthread_mutex_unlock(&completion_lock);
   return signal_state(device);
}

VkResult
pie_vk_sync_settle(struct vk_device *device)
{
   pthread_mutex_lock(&completion_lock);
   settle_locked(NULL, 0, true);
   pthread_mutex_unlock(&completion_lock);
   return signal_state(device);
}

static VkResult
settle_finished(struct vk_device *device)
{
   pthread_mutex_lock(&completion_lock);
   settle_locked(NULL, 0, false);
   pthread_mutex_unlock(&completion_lock);
   prune_failures();
   return signal_state(device);
}

void
pie_vk_sync_publish(void)
{
   const uint64_t deadline = os_time_get_nano() + 1000000000ull;
   pthread_mutex_lock(&completion_lock);
   for (;;) {
      settle_locked(NULL, 0, true);
      if (!waiting_for_job_status() || os_time_get_nano() >= deadline)
         break;
      pthread_mutex_unlock(&completion_lock);
      nanosleep(&(struct timespec){ 0, 1000000 }, NULL);
      pthread_mutex_lock(&completion_lock);
   }
   pthread_mutex_unlock(&completion_lock);
}

static void *
completion_main(void *data)
{
   unsigned idle_status_waits = 0;
   pthread_mutex_lock(&completion_lock);
   for (;;) {
      while (!completions)
         pthread_cond_wait(&completion_added, &completion_lock);
      struct pie_completion *finished = take_completions();
      if (finished) {
         idle_status_waits = 0;
         finish_batch_locked(finished);
         continue;
      }

      IOSurfaceTimelineRef timelines[64];
      uint64_t values[64];
      uint32_t count = 0;
      bool reached = false;
      for (struct pie_completion *completion = completions;
           completion && count < 63; completion = completion->next) {
         const uint32_t last = completion->job_count - 1;
         if (IOSurfaceTimelineWait(completion->jobs[last], completion->job_values[last],
                                   0, 0) != kIOReturnTimeout) {
            reached = true;
            continue;
         }
         timelines[count] = (IOSurfaceTimelineRef)CFRetain(completion->jobs[last]);
         values[count++] = completion->job_values[last];
      }
      timelines[count] = (IOSurfaceTimelineRef)CFRetain(completion_wake);
      values[count++] = completion_wake_value + 1;
      pthread_mutex_unlock(&completion_lock);
      uint64_t timeout = 100000000ull;
      if (reached) {
         timeout = 200000ull << MIN2(idle_status_waits, 6u);
         idle_status_waits++;
      } else {
         idle_status_waits = 0;
      }
      kern_return_t kr = IOSurfaceTimelineWaitMultiple(timelines, values, count, 0, timeout, NULL);
      if (kr != KERN_SUCCESS && kr != kIOReturnTimeout && kr != kIOReturnAborted)
         nanosleep(&(struct timespec){ 0, 1000000 }, NULL);
      for (uint32_t i = 0; i < count; i++)
         CFRelease(timelines[i]);
      pthread_mutex_lock(&completion_lock);
   }
   return NULL;
}

static bool
start_completions(void)
{
   if (completion_started)
      return true;
   completion_wake = IOSurfaceTimelineCreate(0);
   if (!completion_wake)
      return false;
   pthread_attr_t attr;
   pthread_t thread;
   bool started = false;
   if (!pthread_attr_init(&attr)) {
      started = !pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) &&
                !pthread_create(&thread, &attr, completion_main, NULL);
      pthread_attr_destroy(&attr);
   }
   if (!started) {
      CFRelease(completion_wake);
      completion_wake = NULL;
   }
   completion_started = started;
   return started;
}

static bool
finish_now(const struct vk_sync_signal *signals, uint32_t count, bool succeeded)
{
   bool failed = false;
   for (uint32_t i = 0; i < count; i++) {
      if (signals[i].sync->type != &pie_vk_sync_type)
         continue;
      IOSurfaceTimelineRef timeline = pie_timeline(signals[i].sync);
      const uint64_t value = signals[i].signal_value;
      if (!finish_promise(timeline, value, succeeded && !failed ? PIE_SIGNAL : PIE_FAIL))
         failed = true;
   }
   return !failed;
}

static VkResult
finish_registered(struct vk_device *device, struct vk_sync *done,
                  struct pie_completion *completion, enum pie_completion_state state)
{
   VkResult result = VK_SUCCESS;
   if (state == COMPLETION_PENDING) {
      result = vk_sync_wait(device, done, 0, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      state = result == VK_SUCCESS ? completion_state(completion) : COMPLETION_FAILED;
   }
   completion_finish(completion, state == COMPLETION_DONE);
   if (result == VK_SUCCESS && state != COMPLETION_DONE)
      result = vk_device_set_lost(device, "GPU work for an IOSurfaceTimeline failed");
   return result != VK_SUCCESS ? result : signal_state(device);
}

VkResult
pie_vk_sync_signal_after(struct vk_device *device, struct vk_sync *done,
                         const struct vk_sync_signal *signals, uint32_t count,
                         struct pie_vk_sync_op *op)
{
   uint32_t pie_count = 0;
   for (uint32_t i = 0; i < count; i++)
      pie_count += signals[i].sync->type == &pie_vk_sync_type;

   const int context = device->pie_context;
   struct pie_completion *completion =
      calloc(1, sizeof(*completion) + pie_count * sizeof(completion->signals[0]));
   struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(done);
   if (completion && syncobj &&
       (completion->session = pie_drm_session_acquire(context)) &&
       pie_drm_sync_get_points(context, syncobj->syncobj, completion->jobs,
                               completion->job_values, completion->job_ids, PIE_DRM_JOB_POINTS,
                               &completion->job_count) == 0) {
      completion->device = device;
      for (uint32_t i = 0; i < count; i++) {
         if (signals[i].sync->type != &pie_vk_sync_type)
            continue;
         completion->signals[completion->signal_count++] = (struct pie_signal) {
            .timeline = (IOSurfaceTimelineRef)CFRetain(pie_timeline(signals[i].sync)),
            .value = signals[i].signal_value,
         };
      }
      pthread_mutex_lock(&completion_lock);
      enum pie_completion_state state = completion_state(completion);
      for (uint32_t i = 0; i < completion->signal_count; i++)
         promise_mark_queued(completion->signals[i].timeline, completion->signals[i].value);
      bool queued = state == COMPLETION_PENDING && start_completions();
      if (queued) {
         struct pie_completion **tail = &completions;
         while (*tail)
            tail = &(*tail)->next;
         *tail = completion;
         IOSurfaceTimelineSignal(completion_wake, ++completion_wake_value);
         pthread_cond_signal(&completion_added);
         op_end_locked(op);
      }
      pthread_mutex_unlock(&completion_lock);
      if (queued)
         return VK_SUCCESS;
      VkResult finished = finish_registered(device, done, completion, state);
      pie_vk_sync_register_end(op);
      return finished;
   }
   if (completion) {
      for (uint32_t i = 0; i < completion->job_count; i++)
         CFRelease(completion->jobs[i]);
      if (completion->session)
         pie_drm_session_release(completion->session);
      free(completion);
   }

   VkResult result = vk_sync_wait(device, done, 0, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   const bool succeeded = result == VK_SUCCESS && !pie_drm_device_error() &&
                          !vk_device_is_lost_no_report(device);
   if (!finish_now(signals, count, succeeded)) {
      if (!vk_device_is_lost_no_report(device))
         pie_drm_fail_current();
      result = vk_device_set_lost(device, "IOSurfaceTimeline signal after GPU completion failed");
   } else if (result == VK_SUCCESS && !succeeded) {
      result = vk_device_set_lost(device, "GPU work for an IOSurfaceTimeline failed");
   } else if (result == VK_SUCCESS) {
      result = signal_state(device);
   }
   pie_vk_sync_register_end(op);
   return result;
}

VkResult
pie_vk_sync_import_wait(struct vk_device *device, struct vk_sync *point,
                        struct vk_sync *sync, uint64_t value)
{
   struct vk_drm_syncobj *syncobj = vk_sync_as_drm_syncobj(point);
   if (!syncobj)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (IOSurfaceTimelineWait(pie_timeline(sync), value, kIOSurfaceTimelineWaitPending, 0)
       != KERN_SUCCESS)
      return vk_device_set_lost(device, "IOSurfaceTimeline input failed");
   if (pie_drm_sync_set_point(device->pie_context, syncobj->syncobj, pie_timeline(sync), value))
      return vk_device_set_lost(device, "IOSurfaceTimeline wait import failed");
   return VK_SUCCESS;
}

static VkResult
pie_timeline_init(struct vk_device *device, struct vk_sync *sync, uint64_t initial)
{
   return VK_SUCCESS;
}

static void
pie_timeline_finish(struct vk_device *device, struct vk_sync *sync)
{
   IOSurfaceTimelineRef timeline = pie_timeline(sync);
   struct pie_vk_sync *handle = (struct pie_vk_sync *)sync;
   pthread_mutex_lock(&promise_lock);
   for (struct pie_vk_sync **link = &sync_handles; *link; link = &(*link)->next) {
      if (*link == handle) {
         *link = handle->next;
         break;
      }
   }
   prune_failures_locked(tracked_locked(IOSurfaceTimelineGetID(timeline)) ? NULL : timeline);
   pthread_mutex_unlock(&promise_lock);
   CFRelease(timeline);
}

static VkResult
pie_timeline_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   IOSurfaceTimelineRef timeline = pie_timeline(sync);
   pthread_mutex_lock(&promise_lock);
   bool signalled = IOSurfaceTimelineSignal(timeline, value) == KERN_SUCCESS &&
                    IOSurfaceTimelineWait(timeline, value, 0, 0) == KERN_SUCCESS;
   pthread_mutex_unlock(&promise_lock);
   if (!signalled) {
      pie_vk_sync_fail(sync, value);
      return vk_device_set_lost(device, "IOSurfaceTimeline signal failed");
   }
   return VK_SUCCESS;
}

static VkResult
pie_timeline_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value)
{
   if (pie_drm_device_error())
      return vk_device_set_lost(device, "GPU session failed before an IOSurfaceTimeline read");
   VkResult result = settle_finished(device);
   if (result != VK_SUCCESS)
      return result;
   IOSurfaceTimelineRef timeline = pie_timeline(sync);
   uint64_t current = IOSurfaceTimelineGetReachedValue(timeline);
   if (IOSurfaceTimelineGetFailedValue(timeline) ||
       IOSurfaceTimelineWait(timeline, current, 0, 0) != KERN_SUCCESS)
      return vk_device_set_lost(device, "IOSurfaceTimeline value read failed");
   *value = current;
   return VK_SUCCESS;
}

static VkResult
pie_timeline_wait_many(struct vk_device *device, uint32_t count,
                       const struct vk_sync_wait *waits,
                       enum vk_sync_wait_flags flags, uint64_t deadline)
{
   IOSurfaceTimelineRef timelines[64];
   uint64_t values[64];
   const bool any = flags & VK_SYNC_WAIT_ANY;
   const IOSurfaceTimelineWaitOptions pending =
      (flags & VK_SYNC_WAIT_PENDING) ? kIOSurfaceTimelineWaitPending : 0;
   VkResult result = settle_finished(device);
   if (result != VK_SUCCESS || !count)
      return result;
   for (;;) {
      if (vk_device_is_lost_no_report(device))
         return VK_ERROR_DEVICE_LOST;
      if (pie_drm_device_error())
         return vk_device_set_lost(device, "GPU session failed during IOSurfaceTimeline wait");

      bool ready = !any;
      bool slept = false;
      for (uint32_t first = 0; first < count;) {
         uint32_t n = MIN2(count - first, 64u);
         for (uint32_t i = 0; i < n; i++) {
            timelines[i] = pie_timeline(waits[first + i].sync);
            values[i] = waits[first + i].wait_value;
         }
         uint64_t now = os_time_get_nano();
         uint64_t delay = deadline > now && !slept && !(any && ready) ?
            MIN2(deadline - now, count > 64 ? 1000000ull : 10000000ull) : 0;
         kern_return_t kr = n == 1 ?
            IOSurfaceTimelineWait(timelines[0], values[0], pending, delay) :
            IOSurfaceTimelineWaitMultiple(timelines, values, n,
                                          (any ? 0 : kIOSurfaceTimelineWaitAll) | pending,
                                          delay, NULL);
         if (kr != KERN_SUCCESS && kr != kIOReturnTimeout)
            return vk_device_set_lost(device, "IOSurfaceTimeline wait failed");
         if (kr == kIOReturnTimeout)
            slept = true;
         if (any)
            ready |= kr == KERN_SUCCESS;
         else
            ready &= kr == KERN_SUCCESS;
         first += n;
      }
      if (ready)
         return pending && !any ? wait_promises_queued(device, count, waits, deadline) : VK_SUCCESS;
      if ((uint64_t)os_time_get_nano() >= deadline)
         return VK_TIMEOUT;
   }
}

const struct vk_sync_type pie_vk_sync_type = {
   .size = sizeof(struct pie_vk_sync),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY | VK_SYNC_FEATURE_WAIT_PENDING,
   .init = pie_timeline_init,
   .finish = pie_timeline_finish,
   .signal = pie_timeline_signal,
   .get_value = pie_timeline_get_value,
   .wait_many = pie_timeline_wait_many,
};
