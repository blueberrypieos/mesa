/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_pre_rast.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_shader.h"

#include "jm_feedback.h"

static_assert(sizeof(struct panlib_feedback_output) ==
                    sizeof(struct panvk_feedback_output) &&
                 offsetof(struct panlib_feedback_output, buffer) ==
                    offsetof(struct panvk_feedback_output, buffer),
              "the kernels read the outputs of the shader");
static_assert(PANLIB_FEEDBACK_BUFFERS == PANVK_FEEDBACK_BUFFERS &&
                 PANLIB_FEEDBACK_STREAMS == PANVK_FEEDBACK_STREAMS,
              "the same limits");

bool
panvk_per_arch(cmd_init_feedback)(struct panvk_cmd_buffer *cmdbuf,
                                  const struct panvk_feedback_source *source,
                                  struct panvk_feedback_draw *draw)
{
   const struct panvk_cmd_feedback_state *state = &cmdbuf->state.gfx.feedback;
   const struct panvk_feedback_info *info =
      state->active ? source->info : NULL;
   uint32_t buffers = info ? info->buffers_written : 0;
   bool queries = false;

   *draw = (struct panvk_feedback_draw){0};

   for (unsigned b = 0; b < PANVK_FEEDBACK_BUFFERS; b++) {
      if (!state->buffers[b].addr)
         buffers &= ~BITFIELD_BIT(b);
   }

   for (unsigned s = 0; s < PANVK_FEEDBACK_STREAMS; s++)
      queries |= (state->active && state->stream_queries[s]) ||
                 (source->count_prims && state->prim_queries[s]);

   if (!buffers && !queries)
      return true;

   const size_t outputs_B =
      buffers ? info->nr_outputs * sizeof(info->outputs[0]) : 0;
   struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panlib_feedback) + outputs_B, 64);

   if (!mem.gpu)
      return false;

   struct panlib_feedback *fb = mem.cpu;

   *fb = (struct panlib_feedback){
      .buffers_written = buffers,
      .output_vertices = source->output_vertices,
      .offsets = state->offsets,
      .outputs = mem.gpu + sizeof(*fb),
      .prims_per_input = source->prims_per_input,
      .counted = source->counted,
      .vertices = source->vertices,
      .vertex_stride_B = source->vertex_stride_B,
   };

   /* Buffers that are not bound get nothing */
   struct panvk_feedback_output *outputs = (void *)(fb + 1);

   for (uint32_t i = 0; buffers && i < info->nr_outputs; i++) {
      if (buffers & BITFIELD_BIT(info->outputs[i].buffer))
         outputs[fb->nr_outputs++] = info->outputs[i];
   }

   u_foreach_bit(b, buffers) {
      fb->buffers[b] = state->buffers[b].addr;
      fb->sizes[b] = state->buffers[b].size;
      fb->strides[b] = info->strides_B[b];
      fb->output_ends[b] = info->output_ends_B[b];
      fb->buffer_streams[b] = info->buffer_streams[b];
   }

   for (unsigned s = 0; s < PANVK_FEEDBACK_STREAMS; s++) {
      if (state->active)
         fb->stream_queries[s] = state->stream_queries[s];
      if (source->count_prims)
         fb->prim_queries[s] = state->prim_queries[s];
   }

   draw->params = mem.gpu;
   draw->copy = buffers != 0;
   return true;
}

/* Nobody else reads the offsets and the queries of a draw while the next one
 * changes them, because these jobs wait for each other.
 */
static struct panlib_precomp_grid
in_order(const struct panvk_cmd_buffer *cmdbuf, unsigned dep)
{
   return panlib_1d_with_jm_deps(1, dep,
                                 cmdbuf->cur_batch->pre_rast.feedback_job);
}

static void
set_last_job(struct panvk_cmd_buffer *cmdbuf)
{
   cmdbuf->cur_batch->pre_rast.feedback_job =
      cmdbuf->cur_batch->vtc_jc.job_index;
}

uint64_t
panvk_per_arch(cmd_add_feedback)(struct panvk_cmd_buffer *cmdbuf,
                                 const struct panvk_feedback_draw *draw,
                                 uint64_t gs_params, uint32_t prims, bool patched,
                                 unsigned dep)
{
   if (!draw->params)
      return 0;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_feedback_plan(&ctx, in_order(cmdbuf, dep),
                        patched && draw->copy
                           ? PANLIB_BARRIER_JM_SUPPRESS_PREFETCH
                           : PANLIB_BARRIER_NONE,
                        gs_params, draw->params);
   set_last_job(cmdbuf);

   if (!draw->copy)
      return 0;

   panlib_feedback_copy(
      &ctx,
      panlib_1d_with_jm_deps(patched ? 1 : DIV_ROUND_UP(prims, 8),
                             cmdbuf->cur_batch->vtc_jc.job_index, 0),
      PANLIB_BARRIER_NONE, gs_params, draw->params);
   return ctx.job.gpu;
}

void
panvk_per_arch(cmd_count_tess_prims)(struct panvk_cmd_buffer *cmdbuf,
                                     uint64_t tess_params,
                                     uint32_t prim_vertices, unsigned dep)
{
   const uint64_t query = cmdbuf->state.gfx.feedback.prim_queries[0];

   if (!query)
      return;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_query_add_tess(&ctx, in_order(cmdbuf, dep), PANLIB_BARRIER_NONE,
                         tess_params, query, prim_vertices);
   set_last_job(cmdbuf);
}

void
panvk_per_arch(cmd_add_direct_prims)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_feedback_state *state = &cmdbuf->state.gfx.feedback;

   if (!state->direct_prims || !state->prim_queries[0])
      return;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_query_add(&ctx, in_order(cmdbuf, 0), PANLIB_BARRIER_NONE,
                    state->prim_queries[0], state->direct_prims);
   set_last_job(cmdbuf);
   state->direct_prims = 0;
}

/* Transform feedback begins and ends in a render pass, which has a batch */
static void
get_counters(uint32_t first, uint32_t count, const VkBuffer *buffers,
             const VkDeviceSize *offsets,
             uint64_t counters[PANVK_FEEDBACK_BUFFERS])
{
   memset(counters, 0, PANVK_FEEDBACK_BUFFERS * sizeof(counters[0]));

   for (uint32_t i = 0; buffers && i < count; i++) {
      VK_FROM_HANDLE(panvk_buffer, buffer, buffers[i]);

      assert(first + i < PANVK_FEEDBACK_BUFFERS);
      if (buffer)
         counters[first + i] =
            panvk_buffer_gpu_ptr(buffer, offsets ? offsets[i] : 0);
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBindTransformFeedbackBuffersEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBuffer *pBuffers, const VkDeviceSize *pOffsets,
   const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_feedback_state *state = &cmdbuf->state.gfx.feedback;

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(panvk_buffer, buffer, pBuffers[i]);

      assert(firstBinding + i < PANVK_FEEDBACK_BUFFERS);
      state->buffers[firstBinding + i].addr =
         panvk_buffer_gpu_ptr(buffer, pOffsets[i]);
      state->buffers[firstBinding + i].size =
         MIN2(panvk_buffer_range(buffer, pOffsets[i],
                                 pSizes ? pSizes[i] : VK_WHOLE_SIZE),
              UINT32_MAX);
   }
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_feedback_state *state = &cmdbuf->state.gfx.feedback;
   uint64_t counters[PANVK_FEEDBACK_BUFFERS];

   if (!cmdbuf->cur_batch)
      return;

   /* New memory each time, so the draws before can still use theirs */
   state->offsets = panvk_cmd_alloc_dev_mem(
                       cmdbuf, desc,
                       PANVK_FEEDBACK_BUFFERS * sizeof(uint32_t), 16)
                       .gpu;
   if (!state->offsets)
      return;

   get_counters(firstCounterBuffer, counterBufferCount, pCounterBuffers,
                pCounterBufferOffsets, counters);

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_feedback_begin(&ctx, in_order(cmdbuf, 0), PANLIB_BARRIER_NONE,
                         state->offsets, counters[0], counters[1], counters[2],
                         counters[3]);
   set_last_job(cmdbuf);
   state->active = true;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_feedback_state *state = &cmdbuf->state.gfx.feedback;
   uint64_t counters[PANVK_FEEDBACK_BUFFERS];

   if (!cmdbuf->cur_batch)
      return;

   get_counters(firstCounterBuffer, counterBufferCount, pCounterBuffers,
                pCounterBufferOffsets, counters);

   if (state->active &&
       (counters[0] || counters[1] || counters[2] || counters[3])) {
      struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

      panlib_feedback_end(&ctx, in_order(cmdbuf, 0), PANLIB_BARRIER_NONE,
                          state->offsets, counters[0], counters[1],
                          counters[2], counters[3]);
      set_last_job(cmdbuf);
   }

   state->active = false;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirectByteCountEXT)(
   VkCommandBuffer commandBuffer, uint32_t instanceCount,
   uint32_t firstInstance, VkBuffer counterBuffer,
   VkDeviceSize counterBufferOffset, uint32_t counterOffset,
   uint32_t vertexStride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, counterBuffer);

   if (!instanceCount)
      return;

   const uint64_t cmd =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(VkDrawIndirectCommand), 16)
         .gpu;

   panvk_per_arch(cmd_flush_events)(cmdbuf);

   struct panvk_batch *draw_batch = cmdbuf->cur_batch;

   /* The command is written in a batch before the one of the draw */
   if (!cmd || !panvk_per_arch(cmd_begin_pass_batch)(cmdbuf))
      return;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_feedback_draw(&ctx, panlib_1d(1), PANLIB_BARRIER_NONE, cmd,
                        panvk_buffer_gpu_ptr(buffer, counterBufferOffset),
                        counterOffset, vertexStride, instanceCount,
                        firstInstance);

   panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);
   panvk_per_arch(cmd_draw_indirect_address)(cmdbuf, cmd);
}
