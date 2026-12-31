/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#include "pie_drm.h"
#include "pie_gpu.h"
#include "pie_sync.h"
#include "pie_sync_observe.h"
#include "pie_protocol.h"
#include <xf86drm.h>
#include <xf86drmMode.h>
#include "drm-uapi/v3d_drm.h"
#include "drm-uapi/panfrost_drm.h"
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

extern bool util_cache_ops_init(void);
#ifndef ETIME
#define ETIME ETIMEDOUT
#endif
#define CONTEXT_TOKEN 0x50494501
#define MAX_SYNC_HANDLES 4096U
enum bo_index { BY_HANDLE, BY_MAP };
struct bo_record {
   struct pie_gpu_bo bo;
   unsigned refs, maps;
   bool locked, private_heap;
   uint32_t create_flags;
   uint64_t pending_jobs;
   void *map;
   uint16_t child[2][4], next_free;
};
struct bo_table {
   struct bo_record *records;
   struct inherited_bos *saved;
   unsigned capacity;
   uint16_t root[2], first_free;
};
struct inherited_bos {
   struct bo_table bos;
   const struct inherited_bos *previous;
};
_Static_assert(GPUD_GPU_MAX_SESSION_BOS <= UINT16_MAX, "BO slot capacity");
struct query_record { uint32_t local, native; unsigned slot; };
struct drm_session {
   struct pie_gpu *gpu;
   struct pie_sync_pool *sync;
   unsigned refs;
};
static struct drm_session *active_session;
static void (*close_hook)(void);
struct context {
   unsigned refs;
   uint64_t retired_jobs;
#ifdef PIE_ADRENO
   uint16_t first_closing;
   uint32_t msm_fence, msm_queues;
#endif
   struct bo_table bos;
   struct query_record queries[GPUD_GPU_MAX_QUERIES];
};
static struct context device;
static struct pie_gpu_point bo_jobs[GPUD_GPU_MAX_JOBS];
static struct {
   unsigned count, timeline_refs;
#ifdef PIE_ADRENO
   uint32_t fence;
#endif
   bool output_failed;
   uint16_t slots[GPUD_GPU_MAX_BOS + 4];
} job_bos[GPUD_GPU_MAX_JOBS];
_Static_assert(GPUD_GPU_MAX_JOBS==64,"BO job mask capacity");
static struct {uint32_t id,count;} perfmons[256];
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t gpu_lock = PTHREAD_MUTEX_INITIALIZER;
static int result(int error){if(error){errno=error;return -1;}return 0;}
static int context_token = CONTEXT_TOKEN;
static const struct pie_drm_fork_hooks *fork_hooks, *forked_hooks;
static const struct inherited_bos *inherited;
static int fork_setup_error;
static void fork_prepare(void)
{
   pthread_mutex_lock(&lock);
   forked_hooks = __atomic_load_n(&fork_hooks, __ATOMIC_ACQUIRE);
   if (forked_hooks) forked_hooks->prepare();
   pthread_mutex_lock(&gpu_lock);
}
static void fork_parent(void)
{
   pthread_mutex_unlock(&gpu_lock);
   if (forked_hooks) forked_hooks->parent();
   forked_hooks = NULL;
   pthread_mutex_unlock(&lock);
}
static void fork_child(void)
{
   active_session = NULL;
   struct inherited_bos *node = device.bos.saved;
   if (node) {
      node->bos = device.bos;
      node->previous = inherited;
      inherited = node;
   }
   memset(&device, 0, sizeof(device));
   memset(job_bos, 0, sizeof(job_bos));
   memset(bo_jobs, 0, sizeof(bo_jobs));
   memset(perfmons, 0, sizeof(perfmons));
   context_token = context_token <= INT_MAX - 2 ? context_token + 2 : CONTEXT_TOKEN;
   const struct pie_drm_fork_hooks *hooks = __atomic_load_n(&fork_hooks, __ATOMIC_ACQUIRE);
   if (hooks) hooks->child();
   forked_hooks = NULL;
   gpu_lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
   lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
}
__attribute__((constructor)) static void install_fork_handlers(void)
{
   Dl_info info;
   if (!dladdr((const void *)install_fork_handlers, &info) || !info.dli_fname ||
       !dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE))
      fork_setup_error = EIO;
   else
      fork_setup_error = pthread_atfork(fork_prepare, fork_parent, fork_child);
}
static bool inherited_map(void *address)
{
   for (const struct inherited_bos *node = inherited; node; node = node->previous) {
      for (unsigned i = 1; i <= node->bos.capacity; i++) {
         if (node->bos.records[i].maps && node->bos.records[i].map == address)
            return true;
      }
   }
   return false;
}
void pie_drm_set_fork_hooks(const struct pie_drm_fork_hooks *hooks)
{
   __atomic_store_n(&fork_hooks, hooks, __ATOMIC_RELEASE);
}
static struct drm_session *acquire_session(int context)
{
   if (context != context_token) return NULL;
   pthread_mutex_lock(&gpu_lock);
   struct drm_session *session = active_session;
   if (session) session->refs++;
   pthread_mutex_unlock(&gpu_lock);
   return session;
}
static void release_session(struct drm_session *session)
{
   pthread_mutex_lock(&gpu_lock);
   bool last = --session->refs == 0;
   pthread_mutex_unlock(&gpu_lock);
   if (last) {
      pie_sync_pool_destroy(session->sync);
      pie_gpu_close(session->gpu);
      free(session);
   }
}
static uint16_t *bo_link(enum bo_index index, uintptr_t key)
{
   struct bo_table *table = &device.bos;
   uint16_t *link = &table->root[index];
   uintptr_t digits = index == BY_HANDLE ? key : (key >> 12) | (key << (sizeof(key) * 8 - 12));
   while (*link) {
      struct bo_record *record = &table->records[*link];
      uintptr_t stored = index == BY_HANDLE ? record->bo.handle : (uintptr_t)record->map;
      if (stored == key) break;
      link = &record->child[index][digits & 3];
      digits >>= 2;
   }
   return link;
}
static void unlink_bo(enum bo_index index, uint16_t *link)
{
   struct bo_record *record = &device.bos.records[*link];
   uint16_t *leaf = link;
   for (;;) {
      uint16_t *children = device.bos.records[*leaf].child[index];
      unsigned i = 0;
      while (i < 4 && !children[i]) i++;
      if (i == 4) break;
      leaf = &children[i];
   }
   uint16_t slot = *leaf;
   *leaf = 0;
   if (leaf != link) {
      *link = slot;
      memcpy(device.bos.records[slot].child[index], record->child[index], sizeof(record->child[index]));
      memset(record->child[index], 0, sizeof(record->child[index]));
   }
}
static struct bo_record *find_bo(uint32_t handle)
{
   uint16_t slot = *bo_link(BY_HANDLE, handle);
#ifdef PIE_ADRENO
   if (slot && !device.bos.records[slot].refs) return NULL;
#endif
   return slot ? &device.bos.records[slot] : NULL;
}
static int reserve_bo(void)
{
   struct bo_table *table = &device.bos;
   if (table->first_free) return 0;
   unsigned limit = pie_gpu_memory_limits(active_session->gpu)->max_bos;
   if (table->capacity >= limit) return ENOSPC;
   if (!table->saved && !(table->saved = malloc(sizeof(*table->saved)))) return ENOMEM;
   unsigned capacity = table->capacity ? table->capacity * 2 : 32;
   if (capacity > limit) capacity = limit;
   struct bo_record *records = realloc(table->records, (capacity + 1) * sizeof(*records));
   if (!records) return ENOMEM;
   for (unsigned i = capacity; i > table->capacity; i--) {
      records[i] = (struct bo_record){.next_free = table->first_free};
      table->first_free = i;
   }
   table->records = records;
   table->capacity = capacity;
   return 0;
}
static struct bo_record *insert_bo(struct pie_gpu_bo bo)
{
   struct bo_table *table = &device.bos;
   uint16_t slot = table->first_free;
   struct bo_record *record = &table->records[slot];
   table->first_free = record->next_free;
   *record = (struct bo_record){.bo = bo, .refs = 1};
   *bo_link(BY_HANDLE, bo.handle) = slot;
   return record;
}
static int release_queries(unsigned slot, uint64_t deadline_ns)
{
   for (unsigned i = 0; i < GPUD_GPU_MAX_QUERIES; i++) {
      struct query_record *query = &device.queries[i];
      if (!query->native || query->slot != slot) continue;
      struct gpud_gpu_call call = {.opcode = GPUD_GPU_QUERY_DESTROY};
      call.args.wait.handle = query->native;
      int error = pie_gpu_call_until(active_session->gpu, &call, NULL, deadline_ns);
      if (error) return error;
      *query = (struct query_record){0};
   }
   return 0;
}
#ifdef PIE_ADRENO
static int retire_closing(unsigned slot, uint64_t deadline_ns)
{
   uint16_t *next = &device.first_closing;
   while (*next) {
      uint16_t id = *next;
      struct bo_record *record = &device.bos.records[id];
      record->pending_jobs &= ~(1ULL << slot);
      if (record->pending_jobs) {
         next = &record->next_free;
         continue;
      }
      uint16_t *link = bo_link(BY_HANDLE, record->bo.handle);
      int error = pie_gpu_bo_release_until(active_session->gpu, &record->bo, deadline_ns);
      if (error) return pie_gpu_submit_result(active_session->gpu, error);
      *next = record->next_free;
      unlink_bo(BY_HANDLE, link);
      *record = (struct bo_record){.next_free = device.bos.first_free};
      device.bos.first_free = id;
   }
   return 0;
}
#endif
static int retire_bo_jobs(uint64_t deadline_ns)
{
   int error=pie_gpu_error(active_session->gpu);if(error)return error;
   for(unsigned i=0;i<GPUD_GPU_MAX_JOBS;i++){
      struct pie_gpu_point *point=&bo_jobs[i];if(!point->timeline)continue;
      int status=pie_gpu_job_status(active_session->gpu,point->job);
      if(status&&status!=EAGAIN)return status;
      if (status) continue;
      if (!job_bos[i].output_failed) {
         status = pie_gpu_point_status(active_session->gpu, point, false);
         if (status == EAGAIN) continue;
         if (status) return status;
      }
#ifdef PIE_ADRENO
      error = retire_closing(i, deadline_ns);
      if (error) return error;
#endif
      error = release_queries(i, deadline_ns);
      if (error) return error;
      for (unsigned j = 0; j < job_bos[i].count; j++)
         device.bos.records[job_bos[i].slots[j]].pending_jobs &= ~(1ULL << i);
      job_bos[i].count = job_bos[i].timeline_refs = 0;
      job_bos[i].output_failed = false;
      device.retired_jobs++;
      CFRelease(point->timeline);memset(point,0,sizeof(*point));
   }
   return 0;
}
static int reserve_bo_job(unsigned *slot, unsigned refs, uint64_t deadline_ns)
{
   int error = retire_bo_jobs(deadline_ns);
   if (error) return error;
   unsigned limit = pie_gpu_memory_limits(active_session->gpu)->max_jobs;
   unsigned available = limit;
   for (unsigned i = 0; i < limit; i++) {
      if (bo_jobs[i].timeline)
         refs += job_bos[i].timeline_refs;
      else if (available == limit)
         available = i;
   }
   if (available == limit || refs > GPUD_GPU_MAX_TIMELINE_REFS) return EBUSY;
   *slot = available;
   return 0;
}
struct submit_wait {
   struct drm_session *session;
   uint64_t retired, completed, deadline_ns, probe_ns, backoff_ns;
   bool unlocked, output_failed;
};
static int renew_submit_wait(struct submit_wait *wait, uint64_t retired, uint64_t *now)
{
   struct timespec time;
   if (clock_gettime(CLOCK_MONOTONIC, &time)) return EIO;
   *now = (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
   uint64_t completed = pie_gpu_completed(wait->session->gpu);
   if (!wait->deadline_ns || wait->retired != retired || wait->completed != completed) {
      wait->retired = retired;
      wait->completed = completed;
      wait->deadline_ns = *now + 20000000000ULL;
      wait->probe_ns = 0;
   }
   if (!wait->probe_ns) wait->probe_ns = *now + 1000000000;
   return *now >= wait->deadline_ns ? EIO : 0;
}
static int check_submit_wait(struct submit_wait *wait, uint64_t *now)
{
   return renew_submit_wait(wait, device.retired_jobs, now);
}
static int lock_submit_wait(struct submit_wait *wait)
{
   uint64_t now;
   int error;
   while ((error = pthread_mutex_trylock(&lock)) == EBUSY) {
      if (renew_submit_wait(wait, wait->retired, &now)) return EIO;
      nanosleep(&(struct timespec){0, 1000000}, NULL);
   }
   return error;
}
static int wait_oldest_job(int pressure, struct submit_wait *wait)
{
   unsigned slot = GPUD_GPU_MAX_JOBS;
   for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++) {
      if (bo_jobs[i].timeline &&
          (slot == GPUD_GPU_MAX_JOBS || bo_jobs[i].job < bo_jobs[slot].job))
         slot = i;
   }
   if (slot == GPUD_GPU_MAX_JOBS && pressure != ENOSPC) return pressure;
   uint64_t job = slot == GPUD_GPU_MAX_JOBS ? 0 : bo_jobs[slot].job;
   for (;;) {
      int error = retire_bo_jobs(wait->deadline_ns);
      if (error) return error;
      uint64_t now;
      error = check_submit_wait(wait, &now);
      if (error || (job && bo_jobs[slot].job != job)) return error;
      int status = job ? pie_gpu_job_status(wait->session->gpu, job) : 0;
      if (status && status != EAGAIN) return status;
      uint64_t remaining = wait->deadline_ns - now;
      pthread_mutex_unlock(&lock);
      if (job && now >= wait->probe_ns) {
         struct gpud_gpu_memory_limits limits;
         error = pie_gpu_get_memory_limits_until(wait->session->gpu, &limits, wait->deadline_ns);
         wait->probe_ns = 0;
      } else if (status == EAGAIN) {
         error = pie_gpu_wait_job(wait->session->gpu, job, remaining);
      } else {
         wait->backoff_ns = wait->backoff_ns ? wait->backoff_ns * 2 : 1000000;
         if (wait->backoff_ns > 64000000) wait->backoff_ns = 64000000;
         uint64_t pause = remaining < wait->backoff_ns ? remaining : wait->backoff_ns;
         const struct timespec delay = {(time_t)(pause / 1000000000), (long)(pause % 1000000000)};
         nanosleep(&delay, NULL);
      }
      int relock = lock_submit_wait(wait);
      if (relock) {
         wait->unlocked = true;
         return error ? error : relock;
      }
      if (error) return error;
      if (active_session != wait->session) return ENODEV;
      if (!job) return check_submit_wait(wait, &now);
   }
}
static void track_bo_job(uint32_t handle, unsigned slot)
{
   uint16_t id = *bo_link(BY_HANDLE, handle);
   if (!id) return;
   struct bo_record *record = &device.bos.records[id];
   if (record->pending_jobs & (1ULL << slot)) return;
   record->pending_jobs |= 1ULL << slot;
   job_bos[slot].slots[job_bos[slot].count++] = id;
}
int pie_drm_open(uint32_t driver)
{
   if (driver == GPUD_GPU_DRIVER_PANFROST && !util_cache_ops_init()) {
      errno = EIO;
      return -1;
   }
   if (fork_setup_error)
      return result(fork_setup_error);
   pthread_mutex_lock(&lock);
   if(device.refs){
      if(pie_gpu_backend(active_session->gpu)->driver!=driver){pthread_mutex_unlock(&lock);errno=ENODEV;return -1;}
      ++device.refs;pthread_mutex_unlock(&lock);return context_token;
   }
   struct drm_session *session = calloc(1, sizeof(*session));
   if (!session) {
      pthread_mutex_unlock(&lock);
      return result(ENOMEM);
   }
   int error = pie_gpu_open(driver, &session->gpu);
   if (!error) error = pie_sync_pool_create(session->gpu, &session->sync);
   if (error) {
      pie_gpu_close(session->gpu);
      free(session);
      pthread_mutex_unlock(&lock);
      return result(error);
   }
   session->refs = 1;
   device.refs = 1;
   pthread_mutex_lock(&gpu_lock);
   active_session = session;
   pthread_mutex_unlock(&gpu_lock);
   pthread_mutex_unlock(&lock);
   return context_token;
}
static void drop_bo_resources(struct pie_gpu_bo *bo)
{
   if (bo->port) mach_port_deallocate(mach_task_self(), bo->port);
   if (bo->surface) CFRelease(bo->surface);
   *bo = (struct pie_gpu_bo){0};
}
int pie_drm_close(int context)
{
   pthread_mutex_lock(&lock);
   if(context!=context_token||!device.refs){pthread_mutex_unlock(&lock);return result(EBADF);}
   void (*hook)(void) = __atomic_load_n(&close_hook, __ATOMIC_ACQUIRE);
   if (device.refs == 1 && hook) {
      pthread_mutex_unlock(&lock);
      hook();
      pthread_mutex_lock(&lock);
      if(!device.refs){pthread_mutex_unlock(&lock);return result(EBADF);}
   }
   if(--device.refs){pthread_mutex_unlock(&lock);return 0;}
   pthread_mutex_lock(&gpu_lock);
   struct drm_session *session = active_session;
   active_session = NULL;
   pthread_mutex_unlock(&gpu_lock);
   for (unsigned i = 1; i <= device.bos.capacity; i++) {
      struct bo_record *record = &device.bos.records[i];
#ifdef PIE_ADRENO
      if (!record->bo.handle) continue;
#else
      if (!record->refs) continue;
#endif
      if (record->locked) pie_gpu_bo_cpu_end(&record->bo);
      drop_bo_resources(&record->bo);
   }
   free(device.bos.records);
   free(device.bos.saved);
   memset(job_bos, 0, sizeof(job_bos));
   for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++) {
      if (!bo_jobs[i].timeline)
         continue;
      IOSurfaceTimelineFail(bo_jobs[i].timeline, bo_jobs[i].value);
      CFRelease(bo_jobs[i].timeline);
   }
   memset(bo_jobs,0,sizeof(bo_jobs));
   memset(&device, 0, sizeof(device));
   pie_gpu_shutdown(session->gpu);
   release_session(session);
   memset(perfmons, 0, sizeof(perfmons));
   pthread_mutex_unlock(&lock);
   pie_sync_observe_dump();return 0;
}
static int create_bo(uint64_t size, uint32_t flags, bool panfrost,
                     struct pie_gpu_bo **created)
{
   if (flags && (!panfrost || (flags & ~(PANFROST_BO_HEAP | PANFROST_BO_NOEXEC))))
      return ENOTSUP;
   bool private_heap = panfrost && (flags & PANFROST_BO_HEAP);
   if (private_heap && !(flags & PANFROST_BO_NOEXEC)) return ENOTSUP;
   int error = reserve_bo();
   if (error) return error;
   struct pie_gpu_bo bo = {0};
   error = private_heap ?
      pie_gpu_bo_create_heap(active_session->gpu, size, &bo) :
      pie_gpu_bo_create_flags(active_session->gpu, size, &bo,
                              panfrost && !(flags & PANFROST_BO_NOEXEC));
   if (error) return error;
   if ((panfrost ? bo.size : bo.address) > UINT32_MAX) {
      error = pie_gpu_bo_release(active_session->gpu, &bo);
      if (error) drop_bo_resources(&bo);
      return error ? error : ERANGE;
   }
   if (find_bo(bo.handle)) {
      drop_bo_resources(&bo);
      return EPROTO;
   }
   struct bo_record *record = insert_bo(bo);
   record->create_flags = flags;
   record->private_heap = private_heap;
   *created = &record->bo;
   return 0;
}
static int release_bo(uint32_t handle)
{
#ifdef PIE_ADRENO
   int status = retire_bo_jobs(0);
   if (status) return status;
#endif
   uint16_t *link = bo_link(BY_HANDLE, handle);
   uint16_t slot = *link;
   if (!slot) return ENOENT;
   struct bo_record *record = &device.bos.records[slot];
#ifdef PIE_ADRENO
   if (!record->refs) return ENOENT;
#endif
   if (record->refs > 1) {
      record->refs--;
      return 0;
   }
   if (record->maps) return EBUSY;
   if (record->locked) {
      int error = pie_gpu_bo_cpu_end(&record->bo);
      if (error) return error;
      record->locked = false;
   }
#ifdef PIE_ADRENO
   for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++)
      if (bo_jobs[i].timeline) record->pending_jobs |= 1ULL << i;
   if (record->pending_jobs) {
      record->refs = 0;
      record->next_free = device.first_closing;
      device.first_closing = slot;
      return 0;
   }
#endif
   int error = pie_gpu_bo_release(active_session->gpu, &record->bo);
   if (error) return error;
   unlink_bo(BY_HANDLE, link);
   *record = (struct bo_record){.next_free = device.bos.first_free};
   device.bos.first_free = slot;
   return 0;
}
int pie_drm_surface_import(int context,IOSurfaceRef surface,uint32_t *handle,uint64_t *address,uint64_t *size)
{
   if(context!=context_token)return result(EBADF);
   if(!surface||!handle||!address||!size)return result(EINVAL);
#ifdef PIE_ADRENO
   pthread_mutex_lock(&lock);
   struct pie_gpu_bo imported = {0};
   int error = device.refs ? retire_bo_jobs(0) : EINVAL;
   if (!error) error = pie_gpu_bo_import(active_session->gpu, surface, &imported);
#else
   pthread_mutex_lock(&lock);
   struct pie_gpu_bo imported = {0};
   int error = device.refs ? pie_gpu_bo_import(active_session->gpu, surface, &imported) : EINVAL;
#endif
   if(!error){
#ifdef PIE_ADRENO
      uint16_t slot = *bo_link(BY_HANDLE, imported.handle);
      struct bo_record *record = slot ? &device.bos.records[slot] : NULL;
      if (record && !record->refs) {
         uint16_t *next = &device.first_closing;
         while (*next != slot) next = &device.bos.records[*next].next_free;
         *next = record->next_free;
         record->next_free = 0;
         record->pending_jobs = 0;
      }
#else
      struct bo_record *record=find_bo(imported.handle);
#endif
      if(record){++record->refs;drop_bo_resources(&imported);}
      else if ((error = reserve_bo())) {
         if (pie_gpu_bo_release(active_session->gpu, &imported)) drop_bo_resources(&imported);
      } else {
         record = insert_bo(imported);
      }
      if(!error){*handle=record->bo.handle;*address=record->bo.address;*size=record->bo.size;}
   }
#ifdef PIE_ADRENO
   if ((error == ENOMEM || error == ENOSPC) && device.first_closing) error = EAGAIN;
#endif
   pthread_mutex_unlock(&lock);return result(error);
}
#ifdef PIE_ADRENO
int pie_drm_wait_closing(int context)
{
   struct submit_wait wait = {.session = acquire_session(context)};
   if (!wait.session) return result(EBADF);
   pthread_mutex_lock(&lock);
   uint64_t now;
   int error = active_session == wait.session ? check_submit_wait(&wait, &now) : ENODEV;
   if (!error && device.first_closing) error = wait_oldest_job(ENOMEM, &wait);
   if (!wait.unlocked) pthread_mutex_unlock(&lock);
   release_session(wait.session);
   return result(error);
}
#endif
void *pie_drm_map(int context,uint32_t handle,uint64_t length)
{
   pthread_mutex_lock(&lock);
   if(context!=context_token||!device.refs){pthread_mutex_unlock(&lock);errno=EBADF;return MAP_FAILED;}
   struct bo_record *record=find_bo(handle);int error=0;void *map=MAP_FAILED;
   if(!record||!length||length>record->bo.size)error=EINVAL;
   else if(record->private_heap)error=ENOTSUP;
   else{
      if(!record->locked){error=pie_gpu_bo_cpu_begin(&record->bo);if(!error)record->locked=true;}
      if (!error && !record->maps) {
         void *address = pie_gpu_bo_map(&record->bo);
         uint16_t *link = bo_link(BY_MAP, (uintptr_t)address);
         if (!address || *link) {
            error = EIO;
            if (!pie_gpu_bo_cpu_end(&record->bo)) record->locked = false;
         } else {
            record->map = address;
            *link = record - device.bos.records;
         }
      }
      if (!error) {
         record->maps++;
         map = record->map;
      }
   }
   pthread_mutex_unlock(&lock);if(error){errno=error;return MAP_FAILED;}return map;
}
int pie_drm_unmap(void *address,size_t length)
{
   pthread_mutex_lock(&lock);
   uint16_t *link = bo_link(BY_MAP, (uintptr_t)address);
   struct bo_record *record = *link ? &device.bos.records[*link] : NULL;
   int error = 0;
   if (!record) {
      error = inherited_map(address) ? EBADF : EINVAL;
   } else if (!length || length > record->bo.size) {
      error = EINVAL;
   } else if (--record->maps) {
      pie_gpu_cpu_barrier();
   } else {
      unlink_bo(BY_MAP, link);
      record->map = NULL;
      if (record->locked) {
         error = pie_gpu_bo_cpu_end(&record->bo);
         if (!error) record->locked = false;
      }
   }
   pthread_mutex_unlock(&lock);return result(error);
}
static int validate_bos(const uint32_t *handles, unsigned count)
{
   for (unsigned i = 0; i < count; i++)
      if (handles[i] && !find_bo(handles[i]))
         return ENOENT;
   return 0;
}
struct submission {
   struct gpud_gpu_call call;
   uint32_t inputs[MAX_SYNC_HANDLES], outputs[MAX_SYNC_HANDLES];
   uint32_t query_signals[GPUD_GPU_MAX_QUERIES], query_resets[GPUD_GPU_MAX_QUERIES];
   unsigned input_count,output_count,signal_count,reset_count;
   uint64_t query_offset;
   uint32_t access_bos[GPUD_GPU_MAX_BOS];
   unsigned access_count;
};
static int access_bo(struct submission *submission,uint32_t handle)
{
   if(!find_bo(handle))return ENOENT;
   for(unsigned i=0;i<submission->access_count;i++)if(submission->access_bos[i]==handle)return 0;
   if(submission->access_count==GPUD_GPU_MAX_BOS)return E2BIG;
   submission->access_bos[submission->access_count++]=handle;return 0;
}
static int add_sync(uint32_t *handles,unsigned *count,uint32_t handle)
{
   if(!handle)return 0;
   for(unsigned i=0;i<*count;i++)if(handles[i]==handle)return 0;
   if(*count==MAX_SYNC_HANDLES)return E2BIG;
   handles[(*count)++]=handle;return 0;
}
static int blob_copy(struct submission *submission,const void *data,size_t size,uint64_t *offset)
{
   uint32_t at=(submission->call.blob_size+7)&~7U;if(at<8)at=8;
   if(!data||!size||at>GPUD_GPU_MAX_BLOB||size>GPUD_GPU_MAX_BLOB-at)return E2BIG;
   memcpy(submission->call.blob+at,data,size);submission->call.blob_size=at+(uint32_t)size;*offset=at;return 0;
}
static int query_array(struct submission *submission, uint64_t pointer, unsigned count,
                       uint64_t *offset, bool signal)
{
   if (!pointer || !count || count > GPUD_GPU_MAX_QUERIES || submission->query_offset)
      return EINVAL;
   const uint32_t *local = (const void *)(uintptr_t)pointer;
   for (unsigned i = 0; i < count; i++)
      if (!local[i]) return EINVAL;
   uint32_t *handles = signal ? submission->query_signals : submission->query_resets;
   memcpy(handles, local, count * sizeof(*local));
   if (signal) submission->signal_count = count;
   else submission->reset_count = count;
   int error = blob_copy(submission, handles, count * sizeof(*handles), offset);
   if (!error) submission->query_offset = *offset;
   return error;
}
static int reserve_queries(struct submission *submission, unsigned slot, uint64_t deadline_ns)
{
   if (!submission->query_offset) return 0;
   unsigned count = submission->signal_count + submission->reset_count;
   unsigned available = 0;
   for (unsigned i = 0; i < GPUD_GPU_MAX_QUERIES; i++)
      available += !device.queries[i].native;
   if (available < count) return EBUSY;

   const uint32_t *local = submission->signal_count ?
      submission->query_signals : submission->query_resets;
   unsigned n = 0;
   for (unsigned i = 0; n < count; i++) {
      struct query_record *query = &device.queries[i];
      if (query->native) continue;
      struct gpud_gpu_call call = {.opcode = GPUD_GPU_QUERY_CREATE};
      struct gpud_gpu_result_data reply = {0};
      int error = pie_gpu_call_until(active_session->gpu, &call, &reply, deadline_ns);
      if (error) return error;
      if (PIE_PROTOCOL_CHECK(reply.handle, !=, 0)) return EPROTO;
      *query = (struct query_record){local[n], reply.handle, slot};
      memcpy(submission->call.blob + submission->query_offset + n * sizeof(uint32_t),
             &query->native, sizeof(uint32_t));
      n++;
   }
   return 0;
}
static int extensions(struct submission *submission,uint64_t pointer,uint64_t *first);
static int submit_job(struct submission *submission, const uint32_t *bos, unsigned count,
                      const struct pie_gpu_point *inputs, unsigned input_count,
                      struct pie_gpu_point *output, unsigned *slot, struct submit_wait *wait)
{
   uint64_t now;
   int error = check_submit_wait(wait, &now);
   if (error) return error;
   for (;;) {
      error = validate_bos(bos, count);
      if (!error && submission->call.opcode == GPUD_GPU_SUBMIT_TFU)
         error = validate_bos(submission->call.args.tfu.bo_handles, 4);
      if (error) return error;

      error = reserve_bo_job(slot, input_count + 1, wait->deadline_ns);
      if (error) {
         if (error == EBUSY) error = wait_oldest_job(error, wait);
         if (error) return error;
         continue;
      }
      if (wait->retired != device.retired_jobs) {
         error = check_submit_wait(wait, &now);
         if (error) return error;
      }
      error = reserve_queries(submission, *slot, wait->deadline_ns);
      bool pressure = error == EBUSY;
      if (!error) {
         output->timeline = IOSurfaceTimelineCreate(0);
         if (!output->timeline) {
            error = ENOMEM;
         } else {
            pie_gpu_cpu_barrier();
            error = pie_gpu_submit(wait->session->gpu, &submission->call, inputs, input_count,
                                   output, 1, &output->job, wait->deadline_ns);
            if (!error) {
               job_bos[*slot].timeline_refs = input_count + 1;
               return 0;
            }
            CFRelease(output->timeline);
            output->timeline = NULL;
            pressure = error == ENOSPC;
         }
      }
      if (submission->query_offset) {
         int cleanup = release_queries(*slot, wait->deadline_ns);
         if (cleanup) return cleanup;
      }
      if (!pressure) return error;
      error = wait_oldest_job(error, wait);
      if (error) return error;
   }
}
static int submit(struct submission *submission, struct submit_wait *wait)
{
   struct pie_gpu_point inputs[GPUD_GPU_MAX_FENCES]={0};uint32_t input_count=0;
   pthread_mutex_unlock(&lock);
   struct pie_sync_pool *sync = wait->session->sync;
   int error = pie_sync_get_inputs(sync, submission->inputs, submission->input_count,
                                   inputs, GPUD_GPU_MAX_FENCES, &input_count);
   pthread_mutex_lock(&lock);
   if(error)return error;
   unsigned job_slot=0;
   struct pie_gpu_point output = {.value = 1};
   const uint32_t *bos=submission->access_count?submission->access_bos:submission->call.bos;
   unsigned count=submission->access_count?submission->access_count:submission->call.bo_count;
   if (active_session != wait->session)
      error = ENODEV;
   else
      error = submit_job(submission, bos, count, inputs, input_count, &output, &job_slot, wait);
   if(!error){
      bo_jobs[job_slot] = output;
      for(unsigned i=0;i<count;i++)track_bo_job(bos[i],job_slot);
      if(submission->call.opcode==GPUD_GPU_SUBMIT_TFU)for(unsigned i=0;i<4;i++)track_bo_job(submission->call.args.tfu.bo_handles[i],job_slot);
      for(unsigned i=0;i<submission->output_count&&!error;i++)error=pie_sync_set_point(sync,submission->outputs[i],output.timeline,1,output.job);
      for(unsigned i=0;i<submission->signal_count&&!error;i++)error=pie_sync_set_point(sync,submission->query_signals[i],output.timeline,1,output.job);
      if(!error&&submission->reset_count)error=pie_sync_reset(sync,submission->query_resets,submission->reset_count);
      if (error && !IOSurfaceTimelineFail(output.timeline, output.value)) {
         job_bos[job_slot].output_failed = true;
         wait->output_failed = true;
      }
   }
   pie_sync_points_release(inputs,input_count);return error;
}
static int bo_array(struct submission *submission,uint64_t pointer,unsigned count)
{
   if(count>GPUD_GPU_MAX_BOS||(count&&!pointer))return E2BIG;
   const uint32_t *handles=(const uint32_t *)(uintptr_t)pointer;
   for(unsigned i=0;i<count;i++){
      if(!find_bo(handles[i]))return ENOENT;
      bool found=false;for(unsigned j=0;j<submission->call.bo_count;j++)if(submission->call.bos[j]==handles[i]){found=true;break;}
      if(found)continue;
      if(submission->call.bo_count==GPUD_GPU_MAX_BOS)return E2BIG;
      submission->call.bos[submission->call.bo_count++]=handles[i];
   }
   return 0;
}
static int perfmon_array(struct submission *submission,uint64_t pointer,unsigned count,unsigned nperfmons,uint64_t *offset)
{
   if(!pointer||!count||count>GPUD_GPU_MAX_QUERIES||!nperfmons||nperfmons>32)return EINVAL;
   const uint64_t *arrays=(const uint64_t *)(uintptr_t)pointer;uint64_t offsets[GPUD_GPU_MAX_QUERIES];
   for(unsigned i=0;i<count;i++){
      int error=blob_copy(submission,(const void *)(uintptr_t)arrays[i],nperfmons*sizeof(uint32_t),&offsets[i]);if(error)return error;
   }
   return blob_copy(submission,offsets,count*sizeof(offsets[0]),offset);
}
#define BODY_COPY(local,wire) do { _Static_assert(sizeof(local)==sizeof(wire),"native GPU payload layout");memcpy(&(wire),&(local),sizeof(wire)); } while(0)
static int extensions(struct submission *submission,uint64_t pointer,uint64_t *first)
{
   *first=0;uint64_t previous=0;
   for(unsigned level=0;pointer;level++){
      if(level==32)return E2BIG;
      const struct drm_v3d_extension *base=(const struct drm_v3d_extension *)(uintptr_t)pointer;
      if(base->flags)return EINVAL;
      union {struct gpud_gpu_indirect_csd indirect;struct gpud_gpu_timestamp_query timestamp;
         struct gpud_gpu_reset_timestamp_query reset_timestamp;
         struct gpud_gpu_reset_performance_query reset_performance;} wire={0};
      size_t size=0;int error=0;
      switch(base->id){
      case DRM_V3D_EXT_ID_MULTI_SYNC:{
         const struct drm_v3d_multi_sync *multi=(const void *)base;
         if(multi->pad||multi->in_sync_count>MAX_SYNC_HANDLES||multi->out_sync_count>MAX_SYNC_HANDLES||
            (multi->in_sync_count&&!multi->in_syncs)||(multi->out_sync_count&&!multi->out_syncs))return EINVAL;
         const struct drm_v3d_sem *inputs=(const void *)(uintptr_t)multi->in_syncs,*outputs=(const void *)(uintptr_t)multi->out_syncs;
         for(unsigned i=0;i<multi->in_sync_count;i++){
            if(inputs[i].flags||inputs[i].point||inputs[i].mbz[0]||inputs[i].mbz[1])return ENOTSUP;
            error=add_sync(submission->inputs,&submission->input_count,inputs[i].handle);if(error)return error;
         }
         for(unsigned i=0;i<multi->out_sync_count;i++){
            if(outputs[i].flags||outputs[i].point||outputs[i].mbz[0]||outputs[i].mbz[1])return ENOTSUP;
            error=add_sync(submission->outputs,&submission->output_count,outputs[i].handle);if(error)return error;
         }
         break;
      }
      case DRM_V3D_EXT_ID_CPU_INDIRECT_CSD:{
         const struct drm_v3d_indirect_csd *source=(const void *)base;BODY_COPY(*source,wire.indirect);
         if(source->submit.extensions)return ENOTSUP;
         unsigned count=source->submit.bo_handle_count;
         const uint32_t *handles=(const void *)(uintptr_t)source->submit.bo_handles;
         if(!count)return EINVAL;
         if(count>GPUD_GPU_MAX_BOS||!handles)return E2BIG;
         for(unsigned i=0;i<submission->call.bo_count;i++){error=access_bo(submission,submission->call.bos[i]);if(error)return error;}
         for(unsigned i=0;i<count;i++){error=access_bo(submission,handles[i]);if(error)return error;}
         error=access_bo(submission,source->indirect);if(error)return error;
         error=blob_copy(submission,handles,count*sizeof(handles[0]),&wire.indirect.submit.bo_handles);if(error)return error;
         error=add_sync(submission->inputs,&submission->input_count,source->submit.in_sync);if(error)return error;
         error=add_sync(submission->outputs,&submission->output_count,source->submit.out_sync);if(error)return error;
         wire.indirect.submit.in_sync=wire.indirect.submit.out_sync=0;
         size=sizeof(wire.indirect);break;
      }
      case DRM_V3D_EXT_ID_CPU_TIMESTAMP_QUERY:{
         const struct drm_v3d_timestamp_query *source=(const void *)base;BODY_COPY(*source,wire.timestamp);
         error=query_array(submission,source->syncs,source->count,&wire.timestamp.syncs,true);if(error)return error;
         error=blob_copy(submission,(const void *)(uintptr_t)source->offsets,source->count*sizeof(uint32_t),&wire.timestamp.offsets);if(error)return error;
         size=sizeof(wire.timestamp);break;
      }
      case DRM_V3D_EXT_ID_CPU_RESET_TIMESTAMP_QUERY:{
         const struct drm_v3d_reset_timestamp_query *source=(const void *)base;BODY_COPY(*source,wire.reset_timestamp);
         error=query_array(submission,source->syncs,source->count,&wire.reset_timestamp.syncs,false);if(error)return error;
         size=sizeof(wire.reset_timestamp);break;
      }
      case DRM_V3D_EXT_ID_CPU_RESET_PERFORMANCE_QUERY:{
         const struct drm_v3d_reset_performance_query *source=(const void *)base;BODY_COPY(*source,wire.reset_performance);
         error=query_array(submission,source->syncs,source->count,&wire.reset_performance.syncs,false);if(error)return error;
         error=perfmon_array(submission,source->kperfmon_ids,source->count,source->nperfmons,&wire.reset_performance.kperfmon_ids);if(error)return error;
         size=sizeof(wire.reset_performance);break;
      }
      default:return ENOTSUP;
      }
      if(size){
         struct gpud_gpu_extension *extension=(void *)&wire;extension->next=0;
         uint64_t offset=0;error=blob_copy(submission,&wire,size,&offset);if(error)return error;
         if(previous)((struct gpud_gpu_extension *)(submission->call.blob+previous))->next=offset;
         else *first=offset;
         previous=offset;
      }
      pointer=base->next;
   }
   return 0;
}
static int v3d_submit(unsigned long command, void *argument, struct submit_wait *wait)
{
   struct submission submission={0};uint64_t pointer=0;int error=0;
   if(command==DRM_IOCTL_V3D_SUBMIT_CL){
      struct drm_v3d_submit_cl *source=argument;submission.call.opcode=GPUD_GPU_SUBMIT_CL;BODY_COPY(*source,submission.call.args.cl);
      error=bo_array(&submission,source->bo_handles,source->bo_handle_count);if(error)return error;
      error=add_sync(submission.inputs,&submission.input_count,source->in_sync_bcl);if(error)return error;
      error=add_sync(submission.inputs,&submission.input_count,source->in_sync_rcl);if(error)return error;
      error=add_sync(submission.outputs,&submission.output_count,source->out_sync);if(error)return error;
      submission.call.args.cl.bo_handles=0;submission.call.args.cl.in_sync_bcl=submission.call.args.cl.in_sync_rcl=submission.call.args.cl.out_sync=0;
      pointer=source->extensions;error=extensions(&submission,pointer,&submission.call.args.cl.extensions);
      submission.call.args.cl.bo_handle_count=submission.call.bo_count;
      if(!submission.call.args.cl.extensions)submission.call.args.cl.flags&=~DRM_V3D_SUBMIT_EXTENSION;
   }else if(command==DRM_IOCTL_V3D_SUBMIT_CSD){
      struct drm_v3d_submit_csd *source=argument;submission.call.opcode=GPUD_GPU_SUBMIT_CSD;BODY_COPY(*source,submission.call.args.csd);
      error=bo_array(&submission,source->bo_handles,source->bo_handle_count);if(error)return error;
      error=add_sync(submission.inputs,&submission.input_count,source->in_sync);if(error)return error;
      error=add_sync(submission.outputs,&submission.output_count,source->out_sync);if(error)return error;
      submission.call.args.csd.bo_handles=0;submission.call.args.csd.in_sync=submission.call.args.csd.out_sync=0;
      pointer=source->extensions;error=extensions(&submission,pointer,&submission.call.args.csd.extensions);
      submission.call.args.csd.bo_handle_count=submission.call.bo_count;
      if(!submission.call.args.csd.extensions)submission.call.args.csd.flags&=~DRM_V3D_SUBMIT_EXTENSION;
   }else if(command==DRM_IOCTL_V3D_SUBMIT_TFU){
      struct drm_v3d_submit_tfu *source=argument;submission.call.opcode=GPUD_GPU_SUBMIT_TFU;BODY_COPY(*source,submission.call.args.tfu);
      error=add_sync(submission.inputs,&submission.input_count,source->in_sync);if(error)return error;
      error=add_sync(submission.outputs,&submission.output_count,source->out_sync);if(error)return error;
      submission.call.args.tfu.in_sync=submission.call.args.tfu.out_sync=0;
      pointer=source->extensions;error=extensions(&submission,pointer,&submission.call.args.tfu.extensions);
      if(!submission.call.args.tfu.extensions)submission.call.args.tfu.flags&=~DRM_V3D_SUBMIT_EXTENSION;
   }else{
      struct drm_v3d_submit_cpu *source=argument;submission.call.opcode=GPUD_GPU_SUBMIT_CPU;BODY_COPY(*source,submission.call.args.cpu);
      error=bo_array(&submission,source->bo_handles,source->bo_handle_count);if(error)return error;
      pointer=source->extensions;error=extensions(&submission,pointer,&submission.call.args.cpu.extensions);
      submission.call.args.cpu.bo_handles=0;submission.call.args.cpu.bo_handle_count=submission.call.bo_count;
      if(!submission.call.args.cpu.extensions)submission.call.args.cpu.flags&=~DRM_V3D_SUBMIT_EXTENSION;
   }
   if(error)return error;
   return submit(&submission, wait);
}
static int panfrost_submit(void *argument, struct submit_wait *wait)
{
   const struct drm_panfrost_submit *source=argument;struct submission submission={0};submission.call.opcode=GPUD_GPU_PANFROST_SUBMIT;
   int error=bo_array(&submission,source->bo_handles,source->bo_handle_count);if(error)return error;
   if(source->in_sync_count>MAX_SYNC_HANDLES||(source->in_sync_count&&!source->in_syncs))return E2BIG;
   const uint32_t *inputs=(const uint32_t *)(uintptr_t)source->in_syncs;
   for(unsigned i=0;i<source->in_sync_count;i++){error=add_sync(submission.inputs,&submission.input_count,inputs[i]);if(error)return error;}
   error=add_sync(submission.outputs,&submission.output_count,source->out_sync);if(error)return error;
   submission.call.args.panfrost_submit.jc=source->jc;
   submission.call.args.panfrost_submit.requirements=source->requirements;
   submission.call.args.panfrost_submit.bo_handle_count=submission.call.bo_count;
   return submit(&submission, wait);
}
static int wait_bo(uint32_t handle, uint64_t timeout, struct submit_wait *wait)
{
   struct bo_record *record = find_bo(handle);
   if (!record) return ENOENT;
   int error = retire_bo_jobs(0);
   if (error) return error;
   if (record->pending_jobs) {
      if (!timeout) return ETIMEDOUT;
      struct timespec start;
      if (clock_gettime(CLOCK_MONOTONIC, &start)) return EIO;
      for (;;) {
         struct timespec now;
         if (clock_gettime(CLOCK_MONOTONIC, &now)) return EIO;
         uint64_t elapsed = (uint64_t)(now.tv_sec - start.tv_sec) * 1000000000 +
                            now.tv_nsec - start.tv_nsec;
         if (elapsed >= timeout) return ETIMEDOUT;
         uint64_t remaining = timeout - elapsed;
         uint64_t job = 0;
         for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++) {
            if ((record->pending_jobs & (1ULL << i)) && bo_jobs[i].timeline &&
                (!job || bo_jobs[i].job < job))
               job = bo_jobs[i].job;
         }
         struct pie_gpu *gpu = wait->session->gpu;
         pthread_mutex_unlock(&lock);
         int status = job ? pie_gpu_job_status(gpu, job) : 0;
         if (status == EAGAIN) {
            error = pie_gpu_wait_job(gpu, job, remaining);
         } else {
            error = status;
            uint64_t delay = remaining > 1000000 ? 1000000 : remaining;
            nanosleep(&(struct timespec){0, (long)delay}, NULL);
         }
         pthread_mutex_lock(&lock);
         if (active_session != wait->session) return ENODEV;
         if (error) return error;
         record = find_bo(handle);
         if (!record) return ENOENT;
         error = retire_bo_jobs(0);
         if (error) return error;
         if (!record->pending_jobs) break;
      }
   }
   if (record->maps) pie_gpu_cpu_barrier();
   return error;
}
static int panfrost_wait_bo(const struct drm_panfrost_wait_bo *wait, struct submit_wait *session)
{
   if(wait->pad)return EINVAL;
   uint64_t timeout=0;
   if(wait->timeout_ns>0){
      struct timespec now;
      if(clock_gettime(CLOCK_MONOTONIC,&now))return errno?errno:EIO;
      if(now.tv_sec<0||now.tv_nsec<0||now.tv_nsec>=1000000000||
         (uint64_t)now.tv_sec>(UINT64_MAX-(uint64_t)now.tv_nsec)/1000000000)return EOVERFLOW;
      uint64_t current=(uint64_t)now.tv_sec*1000000000+(uint64_t)now.tv_nsec;
      uint64_t deadline=(uint64_t)wait->timeout_ns;
      if(deadline>current)timeout=deadline-current;
   }
   int error=wait_bo(wait->handle,timeout,session);
   return !timeout&&error==ETIMEDOUT?EBUSY:error;
}
#ifdef PIE_ADRENO
#include "pie_msm.h"
#endif
static int ioctl_locked(unsigned long command, void *argument, struct submit_wait *wait)
{
   if(command==DRM_IOCTL_GEM_CLOSE)return release_bo(((struct drm_gem_close *)argument)->handle);
   struct pie_gpu *gpu = wait->session->gpu;
#ifdef PIE_ADRENO
   return msm_ioctl(command, argument, wait);
#endif
   bool pan = pie_gpu_backend(gpu)->driver == GPUD_GPU_DRIVER_PANFROST;
   if((!pan&&command==DRM_IOCTL_V3D_GET_PARAM)||(pan&&command==DRM_IOCTL_PANFROST_GET_PARAM)){
      struct gpud_gpu_call call={.opcode=pan?GPUD_GPU_PANFROST_GET_PARAM:GPUD_GPU_GET_PARAM};
      uint32_t param=pan?((struct drm_panfrost_get_param *)argument)->param:((struct drm_v3d_get_param *)argument)->param;
      if(!pan&&param==DRM_V3D_PARAM_SUPPORTS_MULTISYNC_EXT){((struct drm_v3d_get_param *)argument)->value=1;return 0;}
      call.args.param.param=param;struct gpud_gpu_result_data reply={0};int error=pie_gpu_call(gpu,&call,&reply);
      if(!error){if(pan)((struct drm_panfrost_get_param *)argument)->value=reply.args.param.value;else((struct drm_v3d_get_param *)argument)->value=reply.args.param.value;}
      return error;
   }
   if(!pan&&command==DRM_IOCTL_V3D_CREATE_BO){
      struct drm_v3d_create_bo *create = argument;
      struct pie_gpu_bo *bo;
      int error = create_bo(create->size, create->flags, false, &bo);
      if (error) return error;
      create->handle = bo->handle;
      create->offset = (uint32_t)bo->address;
      return 0;
   }
   if(pan&&command==DRM_IOCTL_PANFROST_CREATE_BO){
      struct drm_panfrost_create_bo *create = argument;
      struct pie_gpu_bo *bo;
      int error = create_bo(create->size, create->flags, true, &bo);
      if (error) return error;
      create->handle = bo->handle;
      create->offset = bo->address;
      create->size = (uint32_t)bo->size;
      return 0;
   }
   if(!pan&&command==DRM_IOCTL_V3D_GET_BO_OFFSET){struct drm_v3d_get_bo_offset *query=argument;struct bo_record *bo=find_bo(query->handle);if(!bo)return ENOENT;query->offset=(uint32_t)bo->bo.address;return 0;}
   if(pan&&command==DRM_IOCTL_PANFROST_GET_BO_OFFSET){struct drm_panfrost_get_bo_offset *query=argument;struct bo_record *bo=find_bo(query->handle);if(!bo)return ENOENT;query->offset=bo->bo.address;return 0;}
   if ((!pan && command == DRM_IOCTL_V3D_MMAP_BO) ||
       (pan && command == DRM_IOCTL_PANFROST_MMAP_BO)) {
      struct drm_v3d_mmap_bo *v3d = argument;
      struct drm_panfrost_mmap_bo *mali = argument;
      struct bo_record *bo = find_bo(pan ? mali->handle : v3d->handle);
      if (!bo) return ENOENT;
      if (bo->private_heap) return ENOTSUP;
      if (pan) mali->offset = mali->handle;
      else v3d->offset = v3d->handle;
      return 0;
   }
   if(!pan&&command==DRM_IOCTL_V3D_WAIT_BO){struct drm_v3d_wait_bo *bo=argument;return wait_bo(bo->handle,bo->timeout_ns,wait);}
   if(pan&&command==DRM_IOCTL_PANFROST_WAIT_BO)return panfrost_wait_bo(argument,wait);
   if ((pan && command == DRM_IOCTL_PANFROST_SUBMIT) ||
       (!pan && (command == DRM_IOCTL_V3D_SUBMIT_CL || command == DRM_IOCTL_V3D_SUBMIT_TFU ||
                 command == DRM_IOCTL_V3D_SUBMIT_CSD || command == DRM_IOCTL_V3D_SUBMIT_CPU))) {
      int error = pan ? panfrost_submit(argument, wait) : v3d_submit(command, argument, wait);
      if (wait->output_failed)
         return error;
      return pie_gpu_submit_result(gpu, error);
   }
   if(pan&&command==DRM_IOCTL_PANFROST_SET_LABEL_BO){struct drm_panfrost_set_label_bo *label=argument;return find_bo(label->handle)?0:ENOENT;}
   if(pan&&command==DRM_IOCTL_PANFROST_MADVISE){struct drm_panfrost_madvise *advice=argument;if(!find_bo(advice->handle))return ENOENT;if(advice->madv>PANFROST_MADV_DONTNEED)return EINVAL;advice->retained=1;return 0;}
   if(pan&&command==DRM_IOCTL_PANFROST_QUERY_BO_INFO){
      struct drm_panfrost_query_bo_info *query=argument;struct bo_record *bo=find_bo(query->handle);if(!bo)return ENOENT;
      query->extra_flags=bo->private_heap?0:DRM_PANFROST_BO_IS_IMPORTED;query->create_flags=bo->create_flags;query->pad=0;return 0;
   }
   if(!pan&&command==DRM_IOCTL_V3D_PERFMON_CREATE){
      struct drm_v3d_perfmon_create *request=argument;struct gpud_gpu_call call={.opcode=GPUD_GPU_PERFMON_CREATE};
      BODY_COPY(*request,call.args.perfmon_create);struct gpud_gpu_result_data reply={0};int error=pie_gpu_call(gpu,&call,&reply);if(error)return error;
      request->id=reply.args.perfmon_create.id?reply.args.perfmon_create.id:reply.handle;
      for(unsigned i=0;i<256;i++)if(!perfmons[i].id){perfmons[i].id=request->id;perfmons[i].count=request->ncounters;return 0;}return ENOSPC;
   }
   if(!pan&&command==DRM_IOCTL_V3D_PERFMON_DESTROY){
      struct drm_v3d_perfmon_destroy *request=argument;struct gpud_gpu_call call={.opcode=GPUD_GPU_PERFMON_DESTROY};call.args.perfmon_destroy.id=request->id;
      int error=pie_gpu_call(gpu,&call,NULL);if(!error)for(unsigned i=0;i<256;i++)if(perfmons[i].id==request->id)memset(&perfmons[i],0,sizeof(perfmons[i]));return error;
   }
   if(!pan&&command==DRM_IOCTL_V3D_PERFMON_GET_VALUES){
      struct drm_v3d_perfmon_get_values *request=argument;unsigned count=0;for(unsigned i=0;i<256;i++)if(perfmons[i].id==request->id){count=perfmons[i].count;break;}
      if(!count||count>32||!request->values_ptr)return EINVAL;
      struct gpud_gpu_call call={.opcode=GPUD_GPU_PERFMON_GET_VALUES};call.args.perfmon_values.id=request->id;struct gpud_gpu_result_data reply={0};
      int error=pie_gpu_call(gpu,&call,&reply);if(!error)memcpy((void *)(uintptr_t)request->values_ptr,reply.args.values,count*sizeof(uint64_t));return error;
   }
   if(!pan&&command==DRM_IOCTL_V3D_PERFMON_GET_COUNTER){
      struct drm_v3d_perfmon_get_counter *request=argument;struct gpud_gpu_call call={.opcode=GPUD_GPU_PERFMON_GET_COUNTER};call.args.perfmon_counter.counter=request->counter;
      struct gpud_gpu_result_data reply={0};int error=pie_gpu_call(gpu,&call,&reply);if(!error)BODY_COPY(reply.args.perfmon_counter,*request);return error;
   }
   if(!pan&&command==DRM_IOCTL_V3D_PERFMON_SET_GLOBAL){
      struct drm_v3d_perfmon_set_global *request=argument;struct gpud_gpu_call call={.opcode=GPUD_GPU_PERFMON_SET_GLOBAL};BODY_COPY(*request,call.args.perfmon_global);return pie_gpu_call(gpu,&call,NULL);
   }
   return ENOTSUP;
}
int drmIoctl(int context,unsigned long command,void *argument)
{
   if(context!=context_token||!argument)return result(EBADF);
   if(command==DRM_IOCTL_SYNCOBJ_WAIT){struct drm_syncobj_wait *wait=argument;return drmSyncobjWait(context,(uint32_t *)(uintptr_t)wait->handles,wait->count_handles,wait->timeout_nsec,wait->flags,&wait->first_signaled);}
   if(command==DRM_IOCTL_SYNCOBJ_RESET||command==DRM_IOCTL_SYNCOBJ_SIGNAL){struct drm_syncobj_array *array=argument;return command==DRM_IOCTL_SYNCOBJ_RESET?drmSyncobjReset(context,(const uint32_t *)(uintptr_t)array->handles,array->count_handles):drmSyncobjSignal(context,(const uint32_t *)(uintptr_t)array->handles,array->count_handles);}
   if(command==DRM_IOCTL_SYNCOBJ_CREATE){struct drm_syncobj_create *create=argument;return drmSyncobjCreate(context,create->flags,&create->handle);}
   if(command==DRM_IOCTL_SYNCOBJ_DESTROY)return drmSyncobjDestroy(context,((struct drm_syncobj_destroy *)argument)->handle);
   if(command==DRM_IOCTL_SYNCOBJ_TRANSFER){struct drm_syncobj_transfer *transfer=argument;return drmSyncobjTransfer(context,transfer->dst_handle,transfer->dst_point,transfer->src_handle,transfer->src_point,transfer->flags);}
   struct submit_wait wait = {.session = acquire_session(context)};
   if (!wait.session) return result(EBADF);
   pthread_mutex_lock(&lock);
   int error = active_session == wait.session ? ioctl_locked(command, argument, &wait) : ENODEV;
   if (!wait.unlocked) pthread_mutex_unlock(&lock);
   release_session(wait.session);
   return result(error);
}
int drmCloseBufferHandle(int context,uint32_t handle){struct drm_gem_close request={.handle=handle};return drmIoctl(context,DRM_IOCTL_GEM_CLOSE,&request);}
drmVersionPtr drmGetVersion(int context)
{
   struct drm_session *session = acquire_session(context);
   if (!session) { errno = EBADF; return NULL; }
   struct gpud_gpu_backend_info backend = *pie_gpu_backend(session->gpu);
   release_session(session);
   drmVersionPtr version=calloc(1,sizeof(*version));if(!version)return NULL;
   version->version_major=backend.major;version->version_minor=backend.minor;version->version_patchlevel=backend.patch;
   if (backend.driver == GPUD_GPU_DRIVER_PANFROST &&
       (backend.major > 1 || (backend.major == 1 && backend.minor > 5))) {
      version->version_major = 1;
      version->version_minor = 5;
      version->version_patchlevel = 0;
   }
#ifdef PIE_ADRENO
   version->version_major = 1;
   version->version_minor = 12;
   version->version_patchlevel = 0;
   memcpy(backend.name, "msm", 4);
#endif
   version->name=strdup((const char *)backend.name);version->desc=strdup("PIE Mach GPU service");version->date=strdup("");
   if(!version->name||!version->desc||!version->date){drmFreeVersion(version);return NULL;}
   version->name_len=(int)strlen(version->name);version->desc_len=(int)strlen(version->desc);return version;
}
void drmFreeVersion(drmVersionPtr version){if(version){free(version->name);free(version->desc);free(version->date);free(version);}}
int drmGetCap(int context,uint64_t capability,uint64_t *value)
{
   if(context!=context_token||pie_drm_current_context()!=context||!value)return result(EBADF);
   if(capability==DRM_CAP_SYNCOBJ){*value=1;return 0;}
   if(capability==DRM_CAP_SYNCOBJ_TIMELINE||capability==DRM_CAP_PRIME||capability==DRM_CAP_ADDFB2_MODIFIERS||capability==DRM_CAP_DUMB_BUFFER){*value=0;return 0;}
   return result(ENOTSUP);
}
int drmSyncobjCreate(int context, uint32_t flags, uint32_t *handle)
{
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   int error = pie_sync_create(session->sync, flags, handle);
   release_session(session);
   return result(error);
}
static int retire_query(uint32_t handle)
{
   for (unsigned i = 0; i < GPUD_GPU_MAX_QUERIES; i++)
      if (device.queries[i].local == handle)
         return retire_bo_jobs(0);
   return 0;
}
int drmSyncobjDestroy(int context,uint32_t handle)
{
   pthread_mutex_lock(&lock);
   int error = context == context_token && device.refs ? retire_query(handle) : EBADF;
   if(!error)error=pie_sync_destroy(active_session->sync,handle);
   pthread_mutex_unlock(&lock);
   return result(error);
}
int drmSyncobjReset(int context,const uint32_t *handles,uint32_t count)
{
   pthread_mutex_lock(&lock);
   int error = context == context_token && device.refs ?
      pie_sync_reset(active_session->sync, handles, count) : EBADF;
   for (unsigned i = 0; !error && i < count; i++)
      error = retire_query(handles[i]);
   pthread_mutex_unlock(&lock);
   return result(error);
}
int drmSyncobjSignal(int context, const uint32_t *handles, uint32_t count)
{
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   int error = pie_sync_signal(session->sync, handles, count);
   release_session(session);
   return result(error);
}
int drmSyncobjWait(int context, uint32_t *handles, unsigned count, int64_t deadline,
                   unsigned flags, uint32_t *first)
{
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   int error = pie_sync_wait(session->sync, handles, count, deadline, flags, first);
   release_session(session);
   return result(error == ETIMEDOUT ? ETIME : error);
}
int pie_drm_sync_merge(int context, uint32_t destination, const uint32_t *sources, uint32_t count)
{
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   int error = pie_sync_merge(session->sync, destination, sources, count);
   error = pie_gpu_submit_result(session->gpu, error);
   release_session(session);
   return result(error);
}
int pie_drm_sync_set_point(int context, uint32_t handle, IOSurfaceTimelineRef timeline, uint64_t value)
{
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   int error = pie_sync_set_point(session->sync, handle, timeline, value, 0);
   release_session(session);
   return result(error);
}
int pie_drm_sync_get_points(int context, uint32_t handle, IOSurfaceTimelineRef *timelines,
                            uint64_t *values, uint64_t *jobs, uint32_t capacity, uint32_t *count)
{
   if (!timelines || !values || !jobs || !count || capacity > PIE_DRM_JOB_POINTS) return result(EINVAL);
   struct drm_session *session = acquire_session(context);
   if (!session) return result(EBADF);
   struct pie_gpu_point points[PIE_DRM_JOB_POINTS];
   int error = pie_sync_get_points(session->sync, handle, points, capacity, count);
   for (uint32_t i = 0; i < *count; i++) {
      timelines[i] = points[i].timeline;
      values[i] = points[i].value;
      jobs[i] = points[i].job;
   }
   release_session(session);
   return result(error);
}
void *pie_drm_session_acquire(int context)
{
   return acquire_session(context);
}
void pie_drm_session_release(void *session)
{
   if (session) release_session(session);
}
int pie_drm_session_status(void *session)
{
   struct drm_session *held = session;
   pthread_mutex_lock(&gpu_lock);
   bool current = active_session == held;
   pthread_mutex_unlock(&gpu_lock);
   if (!current) return ENODEV;
   return pie_gpu_error(held->gpu);
}
int pie_drm_session_job_status(void *session, uint64_t job)
{
   struct drm_session *held = session;
   return job ? pie_gpu_job_status(held->gpu, job) : pie_gpu_error(held->gpu);
}
void pie_drm_session_fail(void *session)
{
   struct drm_session *held = session;
   pie_gpu_submit_result(held->gpu, EIO);
}
void pie_drm_fail_current(void)
{
   struct drm_session *session = acquire_session(context_token);
   if (!session) return;
   pie_gpu_submit_result(session->gpu, EIO);
   release_session(session);
}
void pie_drm_set_close_hook(void (*hook)(void))
{
   __atomic_store_n(&close_hook, hook, __ATOMIC_RELEASE);
}
int drmSyncobjTransfer(int context,uint32_t dst,uint64_t dst_point,uint32_t src,uint64_t src_point,uint32_t flags){if(dst_point||src_point||flags)return result(ENOTSUP);return pie_drm_sync_merge(context,dst,&src,1);}
int drmSyncobjHandleToFD(int context,uint32_t handle,int *fd){(void)context;(void)handle;if(fd)*fd=-1;return result(ENOTSUP);}
int drmSyncobjFDToHandle(int context,int fd,uint32_t *handle){(void)context;(void)fd;(void)handle;return result(ENOTSUP);}
int drmSyncobjImportSyncFile(int context,uint32_t handle,int fd){(void)context;(void)handle;(void)fd;return result(ENOTSUP);}
int drmSyncobjExportSyncFile(int context,uint32_t handle,int *fd){(void)context;(void)handle;if(fd)*fd=-1;return result(ENOTSUP);}
int drmSyncobjTimelineSignal(int context,const uint32_t *handles,uint64_t *points,uint32_t count){(void)context;(void)handles;(void)points;(void)count;return result(ENOTSUP);}
int drmSyncobjTimelineWait(int context,uint32_t *handles,uint64_t *points,unsigned count,int64_t deadline,unsigned flags,uint32_t *first){(void)context;(void)handles;(void)points;(void)count;(void)deadline;(void)flags;(void)first;return result(ENOTSUP);}
int drmSyncobjQuery(int context,uint32_t *handles,uint64_t *points,uint32_t count){(void)context;(void)handles;(void)points;(void)count;return result(ENOTSUP);}
int drmSyncobjQuery2(int context,uint32_t *handles,uint64_t *points,uint32_t count,uint32_t flags){(void)flags;return drmSyncobjQuery(context,handles,points,count);}
int drmPrimeFDToHandle(int context,int fd,uint32_t *handle){(void)context;(void)fd;(void)handle;return result(ENOTSUP);}
int drmPrimeHandleToFD(int context,uint32_t handle,uint32_t flags,int *fd){(void)context;(void)handle;(void)flags;if(fd)*fd=-1;return result(ENOTSUP);}
int pie_drm_current_context(void)
{
   pthread_mutex_lock(&gpu_lock);
   int context = active_session ? context_token : -1;
   pthread_mutex_unlock(&gpu_lock);
   return context;
}
int pie_drm_device_error(void)
{
   pthread_mutex_lock(&gpu_lock);
   int error = active_session ? pie_gpu_error(active_session->gpu) : ENODEV;
   pthread_mutex_unlock(&gpu_lock);
   return error;
}
struct gpud_gpu_memory_limits pie_drm_memory_limits(void)
{
   struct gpud_gpu_memory_limits limits={0};
   pthread_mutex_lock(&lock);
   if(device.refs){
#ifdef PIE_ADRENO
      if (device.first_closing) (void)retire_bo_jobs(0);
#endif
      if(pie_gpu_get_memory_limits(active_session->gpu,&limits))limits=*pie_gpu_memory_limits(active_session->gpu);
   }
   pthread_mutex_unlock(&lock);return limits;
}
void pie_drm_memory_budget(uint64_t *used,uint64_t *budget)
{
   struct gpud_gpu_memory_limits limits=pie_drm_memory_limits();
   *used=limits.session_used_bytes;
   uint64_t remaining=limits.session_bytes-*used;
   if(remaining>limits.available_bytes)remaining=limits.available_bytes;
   *budget=*used+remaining;
   if(!*budget&&limits.session_bytes)*budget=1;
}
uint64_t pie_drm_allocation_limit(uint64_t reserve)
{
   struct gpud_gpu_memory_limits limits=pie_drm_memory_limits();
   return limits.allocation_bytes>reserve?limits.allocation_bytes-reserve:0;
}
int drmSyncobjEventfd(int context,uint32_t handle,uint64_t point,int fd,uint32_t flags){(void)context;(void)handle;(void)point;(void)fd;(void)flags;return result(ENOTSUP);}
int drmGetDevice2(int context,uint32_t flags,drmDevicePtr *out){(void)context;(void)flags;if(out)*out=NULL;return result(ENOTSUP);}
int drmGetDevices2(uint32_t flags,drmDevicePtr devices[],int maximum){(void)flags;(void)devices;(void)maximum;return 0;}
void drmFreeDevice(drmDevicePtr *device){if(device)*device=NULL;}
void drmFreeDevices(drmDevicePtr devices[],int count){for(int i=0;i<count;i++)drmFreeDevice(&devices[i]);}
int drmIsKMS(int context){(void)context;return 0;}
drmModeResPtr drmModeGetResources(int context){(void)context;errno=ENOTSUP;return NULL;}
void drmModeFreeResources(drmModeResPtr resource){free(resource);}
drmModeConnectorPtr drmModeGetConnector(int context,uint32_t connector){(void)context;(void)connector;errno=ENOTSUP;return NULL;}
void drmModeFreeConnector(drmModeConnectorPtr connector){free(connector);}
