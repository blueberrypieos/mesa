/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#include "drm-uapi/msm_drm.h"
#include "piegpu_adreno.h"

static int msm_param(struct drm_msm_param *request)
{
   if (request->pipe != MSM_PIPE_3D0 || request->len || request->pad) return EINVAL;
   switch (request->param) {
   case MSM_PARAM_GPU_ID: case MSM_PARAM_GMEM_SIZE: case MSM_PARAM_CHIP_ID:
   case MSM_PARAM_MAX_FREQ: case MSM_PARAM_GMEM_BASE: case MSM_PARAM_FAULTS:
   case MSM_PARAM_SUSPENDS: case MSM_PARAM_HIGHEST_BANK_BIT:
   case MSM_PARAM_UBWC_SWIZZLE: case MSM_PARAM_MACROTILE_MODE:
   case MSM_PARAM_UCHE_TRAP_BASE:
      break;
   default:
      return EINVAL;
   }
   struct gpud_gpu_call call = {.opcode = PIEGPU_ADRENO_GET_PARAM};
   struct gpud_gpu_result_data reply = {0};
   struct piegpu_adreno_get_param query = {.param = request->param};
   memcpy(&call.args, &query, sizeof(query));
   int error = pie_gpu_call(active_session->gpu, &call, &reply);
   if (error) return error;
   memcpy(&query, &reply.args, sizeof(query));
   request->value = query.value;
   return 0;
}
static int msm_allocate(uint64_t size, struct pie_gpu_bo *bo, struct submit_wait *wait)
{
   for (;;) {
      int error = reserve_bo();
      if (!error) error = pie_gpu_bo_create(wait->session->gpu, size, bo);
      if ((error != ENOMEM && error != ENOSPC) || !device.first_closing) return error;
      uint64_t now;
      error = check_submit_wait(wait, &now);
      if (!error) error = wait_oldest_job(ENOMEM, wait);
      if (error) return error;
   }
}
static int msm_new(struct drm_msm_gem_new *request, struct submit_wait *wait)
{
   if ((request->flags & MSM_BO_CACHE_MASK) != MSM_BO_WC ||
       (request->flags & ~(MSM_BO_WC | MSM_BO_GPU_READONLY)))
      return ENOTSUP;
   struct pie_gpu_bo bo = {0}, crossing[4];
   unsigned count = 0;
   int error;
   for (;;) {
      error = msm_allocate(request->size, &bo, wait);
      if (error || bo.address >> 32 == (bo.address + bo.size - 1) >> 32) break;
      if (count == sizeof(crossing) / sizeof(crossing[0])) {
         if (pie_gpu_bo_release(wait->session->gpu, &bo)) drop_bo_resources(&bo);
         error = ENOMEM;
         break;
      }
      crossing[count++] = bo;
      bo = (struct pie_gpu_bo){0};
   }
   while (count > 0) {
      count--;
      if (pie_gpu_bo_release(wait->session->gpu, &crossing[count])) {
         drop_bo_resources(&crossing[count]);
         error = EIO;
      }
   }
   if (error) {
      if (bo.handle && pie_gpu_bo_release(wait->session->gpu, &bo)) drop_bo_resources(&bo);
      return error;
   }
   if (*bo_link(BY_HANDLE, bo.handle)) {
      drop_bo_resources(&bo);
      return EPROTO;
   }
   request->handle = insert_bo(bo)->bo.handle;
   return 0;
}
static int msm_info(struct drm_msm_gem_info *request)
{
   const struct bo_record *record = find_bo(request->handle);
   if (!record) return ENOENT;
   if (request->pad) return EINVAL;
   switch (request->info) {
   case MSM_INFO_GET_OFFSET: request->value = record->bo.handle; return 0;
   case MSM_INFO_GET_IOVA: request->value = record->bo.address; return 0;
   case MSM_INFO_GET_FLAGS: request->value = MSM_BO_WC; return 0;
   case MSM_INFO_SET_NAME: return 0;
   default: return ENOTSUP;
   }
}
static int wait_job_unlocked(uint64_t job, uint64_t remaining, struct submit_wait *wait)
{
   struct pie_gpu *gpu = wait->session->gpu;
   int error;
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
   return active_session != wait->session ? ENODEV : error;
}
static int msm_wait_fence(const struct drm_msm_wait_fence *request, struct submit_wait *wait)
{
   if ((request->flags & ~MSM_WAIT_FENCE_FLAGS) || request->timeout.tv_sec < 0 ||
       request->timeout.tv_nsec < 0 || request->timeout.tv_nsec >= 1000000000 ||
       !request->queueid || request->queueid > device.msm_queues || request->fence > device.msm_fence)
      return EINVAL;
   uint64_t deadline = (uint64_t)request->timeout.tv_sec > UINT64_MAX / 1000000000 - 1 ? UINT64_MAX :
      (uint64_t)request->timeout.tv_sec * 1000000000 + (uint64_t)request->timeout.tv_nsec;
   for (;;) {
      int error = retire_bo_jobs(0);
      if (error) return error;
      uint64_t job = 0;
      for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++) {
         if (bo_jobs[i].timeline && job_bos[i].fence <= request->fence &&
             (!job || bo_jobs[i].job < job))
            job = bo_jobs[i].job;
      }
      if (!job) {
         pie_gpu_cpu_barrier();
         return 0;
      }
      struct timespec time;
      if (clock_gettime(CLOCK_MONOTONIC, &time)) return EIO;
      uint64_t now = (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
      if (now >= deadline) return ETIMEDOUT;
      error = wait_job_unlocked(job, deadline - now, wait);
      if (error) return error;
   }
}
static int msm_syncs(uint32_t *handles, unsigned *count, uint64_t pointer, unsigned entries, unsigned stride)
{
   if (entries > MAX_SYNC_HANDLES) return E2BIG;
   if (entries && (!pointer || stride < sizeof(struct drm_msm_syncobj))) return EINVAL;
   for (unsigned i = 0; i < entries; i++) {
      const struct drm_msm_syncobj *sync = (const void *)(uintptr_t)(pointer + (uint64_t)i * stride);
      if (!sync->handle) return EINVAL;
      if (sync->flags || sync->point) return ENOTSUP;
      int error = add_sync(handles, count, sync->handle);
      if (error) return error;
   }
   return 0;
}
static uint32_t msm_job_size(const struct drm_msm_gem_submit_cmd *cmds, uint32_t remaining)
{
   if (remaining <= PIEGPU_ADRENO_MAX_COMMANDS) return remaining;
   for (uint32_t n = PIEGPU_ADRENO_MAX_COMMANDS; n; n--)
      if (cmds[n - 1].pad == PIE_MSM_JOB_END) return n;
   return 0;
}
static int msm_submit(struct drm_msm_gem_submit *request, struct submit_wait *wait)
{
   struct submission submission = {0};
   const uint32_t options = MSM_SUBMIT_NO_IMPLICIT | MSM_SUBMIT_SYNCOBJ_IN | MSM_SUBMIT_SYNCOBJ_OUT;
   if ((request->flags & ~options) != MSM_PIPE_3D0) return ENOTSUP;
   if (request->pad || !request->queueid || request->queueid > device.msm_queues) return EINVAL;
   int error = 0;
   if (request->flags & MSM_SUBMIT_SYNCOBJ_IN)
      error = msm_syncs(submission.inputs, &submission.input_count, request->in_syncobjs,
                        request->nr_in_syncobjs, request->syncobj_stride);
   if (!error && (request->flags & MSM_SUBMIT_SYNCOBJ_OUT))
      error = msm_syncs(submission.outputs, &submission.output_count, request->out_syncobjs,
                        request->nr_out_syncobjs, request->syncobj_stride);
   if (error) return error;
   if (!request->nr_cmds || !request->cmds || !request->bos) return EINVAL;
   const struct drm_msm_gem_submit_cmd *cmds = (const void *)(uintptr_t)request->cmds;
   const struct drm_msm_gem_submit_bo *bos = (const void *)(uintptr_t)request->bos;
   struct gpud_gpu_call *call = &submission.call;
   call->opcode = PIEGPU_ADRENO_SUBMIT;
   for (uint32_t i = 0; i < request->nr_cmds; i++) {
      if (cmds[i].type != MSM_SUBMIT_CMD_BUF || cmds[i].nr_relocs) return ENOTSUP;
      if (cmds[i].submit_idx >= request->nr_bos) return EINVAL;
      const struct bo_record *bo = find_bo(bos[cmds[i].submit_idx].handle);
      if (!bo || !cmds[i].size || ((cmds[i].submit_offset | cmds[i].size) & 3) ||
          (uint64_t)cmds[i].submit_offset + cmds[i].size > bo->bo.size)
         return EINVAL;
   }
   for (uint32_t first = 0; first < request->nr_cmds;) {
      uint32_t count = msm_job_size(cmds + first, request->nr_cmds - first);
      if (!count) return E2BIG;
      first += count;
   }
   if (!(request->flags & MSM_SUBMIT_NO_IMPLICIT)) {
      for (uint32_t i = 0; i < request->nr_bos; i++) {
         if (bos[i].flags & MSM_SUBMIT_BO_NO_IMPLICIT) continue;
         error = bo_array(&submission, (uintptr_t)&bos[i].handle, 1);
         if (error) return error;
      }
   }

   struct pie_sync_pool *sync = wait->session->sync;
   struct pie_gpu_point inputs[GPUD_GPU_MAX_FENCES] = {0};
   uint32_t input_count = 0;
   pthread_mutex_unlock(&lock);
   error = pie_sync_get_inputs(sync, submission.inputs, submission.input_count,
                               inputs, GPUD_GPU_MAX_FENCES, &input_count);
   pthread_mutex_lock(&lock);
   if (error) return error;
   if (active_session != wait->session) {
      pie_sync_points_release(inputs, input_count);
      return ENODEV;
   }

   struct piegpu_adreno_command *commands = (void *)call->blob;
   _Static_assert(PIEGPU_ADRENO_MAX_COMMANDS * sizeof(*commands) <= GPUD_GPU_MAX_BLOB, "Adreno command table");
   for (uint32_t first = 0; first < request->nr_cmds;) {
      uint32_t count = msm_job_size(cmds + first, request->nr_cmds - first);
      const struct piegpu_adreno_submit args = {.command_count = count};
      memcpy(&call->args, &args, sizeof(args));
      memset(call->blob, 0, sizeof(call->blob));
      call->blob_size = count * sizeof(*commands);
      for (uint32_t i = 0; i < count; i++) {
         const struct drm_msm_gem_submit_cmd *cmd = &cmds[first + i];
         commands[i] = (struct piegpu_adreno_command){
            bos[cmd->submit_idx].handle, cmd->submit_offset, cmd->size, 0
         };
      }
      unsigned slot;
      struct pie_gpu_point output = {.value = 1};
      error = submit_job(&submission, call->bos, call->bo_count, inputs, input_count,
                         &output, &slot, wait);
      pie_sync_points_release(inputs, input_count);
      if (error) return first ? EIO : error;
      bo_jobs[slot] = output;
      if (device.msm_fence == INT_MAX) return EIO;
      job_bos[slot].fence = ++device.msm_fence;
      first += count;
      if (first < request->nr_cmds) {
         input_count = 1;
         inputs[0] = output;
         CFRetain(output.timeline);
      } else {
         for (unsigned i = 0; i < submission.output_count; i++)
            if (pie_sync_set_point(sync, submission.outputs[i], output.timeline, 1, output.job))
               return EIO;
      }
   }
   request->fence = device.msm_fence;
   return 0;
}
static int msm_ioctl(unsigned long command, void *argument, struct submit_wait *wait)
{
   struct pie_gpu *gpu = wait->session->gpu;
   int error = pie_gpu_error(gpu);
   if (error) return error;
#define MSM_REQUEST(name) ((uint32_t)DRM_IOCTL_MSM_##name & ~IOC_DIRMASK)
   switch ((uint32_t)command & ~IOC_DIRMASK) {
   case MSM_REQUEST(GET_PARAM): return msm_param(argument);
   case MSM_REQUEST(GEM_NEW): return msm_new(argument, wait);
   case MSM_REQUEST(GEM_INFO): return msm_info(argument);
   case MSM_REQUEST(WAIT_FENCE): return msm_wait_fence(argument, wait);
   case MSM_REQUEST(SUBMITQUEUE_NEW): {
      struct drm_msm_submitqueue *queue = argument;
      if (queue->flags) return ENOTSUP;
      if (queue->prio) return EINVAL;
      if (device.msm_queues == UINT32_MAX) return ENOSPC;
      queue->id = ++device.msm_queues;
      return 0;
   }
   case MSM_REQUEST(SUBMITQUEUE_CLOSE): {
      uint32_t id = *(const uint32_t *)argument;
      return id && id <= device.msm_queues ? 0 : ENOENT;
   }
   case MSM_REQUEST(GEM_SUBMIT):
      error = msm_submit(argument, wait);
      if ((error == ENOMEM || error == E2BIG || error == ENOSPC) && !pie_gpu_error(gpu))
         return error;
      return pie_gpu_submit_result(gpu, error);
   default: return ENOTSUP;
   }
#undef MSM_REQUEST
}
static int command(int context, unsigned long direction, unsigned long index, void *data, unsigned long size)
{
   return drmIoctl(context, DRM_IOC(direction, DRM_IOCTL_BASE, DRM_COMMAND_BASE + index, size), data) ? -errno : 0;
}
int drmCommandWrite(int context, unsigned long index, void *data, unsigned long size)
{
   return command(context, DRM_IOC_WRITE, index, data, size);
}
int drmCommandWriteRead(int context, unsigned long index, void *data, unsigned long size)
{
   return command(context, DRM_IOC_READWRITE, index, data, size);
}
