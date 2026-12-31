/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * Copyright © 2024 Collabora Ltd.
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_pre_rast.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_shader.h"

#include "draw_helper.h"
#include "pan_jc.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "tessellation.h"

/* Memory of one draw that the GPU writes to */
struct panvk_tess_data {
   struct poly_tess_params tess;
   struct panvk_sw_vs_params vs;
   struct poly_indirect_draw draw;
   uint32_t _pad;
   struct libpan_draw_helper_index_min_max_result index_range;
   struct panlib_tess_targets targets;
   struct poly_heap heap;
   struct panvk_sw_vs_params tes;
};

static enum poly_tess_partitioning
translate_spacing(uint8_t spacing)
{
   switch (spacing) {
   case TESS_SPACING_FRACTIONAL_ODD:
      return POLY_TESS_PARTITIONING_FRACTIONAL_ODD;
   case TESS_SPACING_FRACTIONAL_EVEN:
      return POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;
   default:
      return POLY_TESS_PARTITIONING_INTEGER;
   }
}

/* The modes of both tessellation stages. For a pipeline they are the same. */
static struct panvk_tess_info
tess_modes(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_tess_info *tcs = &cmdbuf->state.gfx.tcs.shader->tess;
   struct panvk_tess_info modes = cmdbuf->state.gfx.tes.shader->tess;

   modes.mode |= tcs->mode;
   modes.spacing |= tcs->spacing;
   modes.ccw |= tcs->ccw;
   modes.points |= tcs->points;

   return modes;
}

/* What the tessellator can write for one patch, at the highest levels */
static void
max_patch_size(const struct panvk_tess_info *tes, uint32_t *vertices,
               uint32_t *indices)
{
   switch (tes->mode) {
   case TESS_PRIMITIVE_ISOLINES:
      *vertices = 64 * 65;
      *indices = 64 * 64 * 2;
      break;
   case TESS_PRIMITIVE_TRIANGLES:
      *vertices = 3169;
      *indices = 64 * 64 * 3 / 2 * 3;
      break;
   default:
      *vertices = 65 * 65;
      *indices = 64 * 64 * 2 * 3;
      break;
   }

   if (tes->points)
      *indices = *vertices;
}

static VkResult prepare_tess_descs(struct panvk_cmd_buffer *cmdbuf,
                                   struct panvk_pre_rast_draw *base);

static unsigned launch_tess(struct panvk_cmd_buffer *cmdbuf,
                            const struct panvk_pre_rast_draw *base,
                            uint64_t vs_attribs, uint64_t vs_attrib_bufs,
                            const struct pan_ptr *vs_copy_desc,
                            const struct pan_ptr *fs_copy_desc,
                            uint32_t layer_count);

bool
panvk_per_arch(cmd_init_tess_draw)(struct panvk_cmd_buffer *cmdbuf,
                                   struct panvk_tess_draw *draw,
                                   uint32_t layer_count, bool before_gs)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   struct panvk_pre_rast_draw *base = &draw->base;
   struct panvk_api_draw *api = &base->api;
   const struct panvk_tess_info *vs = &cmdbuf->state.gfx.vs.shader->tess;
   const struct panvk_tess_info *tcs = &cmdbuf->state.gfx.tcs.shader->tess;
   const struct panvk_tess_info modes = tess_modes(cmdbuf), *tes = &modes;
   const uint32_t patch_size = dyns->ts.patch_control_points;
   const uint64_t patches =
      (uint64_t)(api->vertex_count / patch_size) * api->instance_count;

   if (!patches && !api->indirect_cmd)
      return false;

   const uint32_t layers = before_gs ? 1 : layer_count;
   uint32_t varying_stride_B, varying_extra_B;
   uint32_t patch_vertices, patch_indices;

   /* Before a geometry shader the evaluation shader writes its outputs to the
    * memory of the pass. Otherwise it is the vertex shader of the draw.
    */
   if (before_gs) {
      varying_stride_B = util_bitcount64(modes.per_vertex_outputs) * 16;
      varying_extra_B = 2 * PANLIB_TESS_TES_EXTRA_B;
   } else {
      panvk_per_arch(cmd_pre_rast_varying_size)(cmdbuf, 1, &varying_stride_B,
                                                &varying_extra_B);
   }
   max_patch_size(tes, &patch_vertices, &patch_indices);

   /* The largest draw of one patch, and what the shaders before the tessellator
    * need for a patch
    */
   const uint64_t patch_B =
      patch_indices * 4 +
      patch_vertices * (sizeof(struct poly_tess_point) +
                        (uint64_t)varying_stride_B * layers);
   const uint32_t patch_setup_B =
      patch_size * util_bitcount64(vs->per_vertex_outputs) * 16 +
      tcs->tcs_stride_B + 2 * sizeof(uint32_t);

   const uint32_t cores = panvk_per_arch(core_count)(dev);
   const uint32_t max_vertices =
      before_gs
         ? MAX2(PANVK_PART_INVOCATIONS * cores /
                   panvk_per_arch(shader_cost)(
                      panvk_sw_tes_variant(cmdbuf->state.gfx.tes.shader)),
                1)
         : MAX2(PANVK_PASS_VERTICES * cores /
                   panvk_per_arch(shader_cost)(get_hw_vs(cmdbuf)),
                1);
   const uint32_t setup_cost =
      patch_size * panvk_per_arch(shader_cost)(get_vs_variant(cmdbuf)) +
      tcs->tcs_vertices_out *
         panvk_per_arch(shader_cost)(
            panvk_shader_only_variant(cmdbuf->state.gfx.tcs.shader));

   if (!panvk_per_arch(init_pre_rast_heap)(dev, before_gs)) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   /* Small draws share a batch. The others are done in parts. */
   const uint64_t heap_B = pan_kmod_bo_size(dev->pre_rast.heap->bo);
   const uint64_t extra_B =
      PANVK_PRE_RAST_EXTRA_B + (uint64_t)varying_extra_B * layers;
   const bool small = !api->indirect_cmd && !before_gs && extra_B < heap_B &&
                      patches <= (heap_B - extra_B) / patch_B &&
                      patches * patch_vertices * layers <= max_vertices &&
                      patches * setup_cost <= PANVK_PART_INVOCATIONS * cores;

   struct panlib_tess_loop loop = {0};
   uint64_t vs_out = 0, tcs_out = 0, counts = 0, layer_cmds = 0;

   if (small) {
      draw->patches = api->vertex_count / patch_size;
      api->vertex_count = draw->patches * patch_size;
      base->heap_B = patches * patch_B + extra_B;
      base->tiler_B = panvk_per_arch(pre_rast_tiler_size)(
         patches * patch_indices, layer_count);

      counts = panvk_per_arch(cmd_alloc_pre_rast_output)(
         cmdbuf, patches * 2 * sizeof(uint32_t));
      tcs_out = panvk_per_arch(cmd_alloc_pre_rast_output)(
         cmdbuf, patches * tcs->tcs_stride_B);
      vs_out = panvk_per_arch(cmd_alloc_pre_rast_output)(
         cmdbuf, patches * patch_size *
                    util_bitcount64(vs->per_vertex_outputs) * 16);
      if (!counts || !tcs_out || !vs_out)
         goto oom;
   } else {
      const uint64_t max_patches = MAX2(
         MIN3((heap_B - PANVK_PRE_RAST_EXTRA_B) / patch_setup_B,
              PANVK_PART_INVOCATIONS * cores / setup_cost,
              BITFIELD_BIT(2 * POLY_TESS_PATCH_ID_BITS)),
         1);

      const uint32_t max_heap_B =
         (before_gs ? MIN2(dev->pre_rast.max_pass_B, PANVK_TESS_GS_PASS_B)
                    : dev->pre_rast.max_pass_B) -
         PANVK_PRE_RAST_EXTRA_B;

      /* The largest patch decides how many layers a pass can have */
      const uint64_t patch_lists_B =
         patch_indices * 4 +
         patch_vertices * sizeof(struct poly_tess_point) +
         PANVK_PRE_RAST_EXTRA_B;
      const uint64_t patch_layer_B =
         (uint64_t)patch_vertices * varying_stride_B + varying_extra_B;
      const uint32_t pass_layers =
         CLAMP(MIN2((max_heap_B - patch_lists_B) / patch_layer_B,
                    max_vertices / patch_vertices),
               1, layers);

      if (pass_layers < layers) {
         layer_cmds =
            panvk_cmd_alloc_dev_mem(
               cmdbuf, desc, layers * sizeof(struct poly_indirect_draw), 64)
               .gpu;
         if (!layer_cmds)
            goto oom;
      }

      loop = (struct panlib_tess_loop){
         .part.max_heap_B = max_heap_B,
         .max_patches = api->indirect_cmd ? max_patches
                                           : MIN2(max_patches, patches),
         .max_vertices = MAX2(max_vertices / pass_layers, patch_vertices),
         .varying_stride_B = varying_stride_B * pass_layers,
         .varying_extra_B = varying_extra_B * pass_layers,
         .layers = layers,
         .pass_layers = pass_layers,
      };

      if (!panvk_per_arch(cmd_alloc_part_loop)(cmdbuf, base, &loop,
                                               sizeof(loop)))
         goto oom;

      /* The setup kernel sets the size of the jobs */
      draw->patches = 1;
      api->vertex_count = patch_size;
      api->instance_count = 1;
      api->first_index = 0;
   }

   struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panvk_tess_data), 64);
   if (!mem.gpu)
      goto oom;

   struct panvk_tess_data *data = mem.cpu;

   memset(data, 0, sizeof(*data));
   draw->tess_params = mem.gpu + offsetof(struct panvk_tess_data, tess);
   base->vertex_params = mem.gpu + offsetof(struct panvk_tess_data, vs);
   base->draw_cmd = layer_cmds
                       ? layer_cmds
                       : mem.gpu + offsetof(struct panvk_tess_data, draw);
   base->draw_cmd_stride = layer_cmds ? sizeof(struct poly_indirect_draw) : 0;
   base->index_range = mem.gpu + offsetof(struct panvk_tess_data, index_range);
   base->index_size = sizeof(uint32_t);
   draw->targets_cpu = &data->targets;
   draw->targets = mem.gpu + offsetof(struct panvk_tess_data, targets);

   if (panvk_priv_mem_check_alloc(base->loop)) {
      base->heap = panvk_priv_mem_dev_addr(base->loop) +
                   offsetof(struct panlib_tess_loop, part.heap);
   } else {
      base->heap = mem.gpu + offsetof(struct panvk_tess_data, heap);
   }

   data->tess = (struct poly_tess_params){
      .heap = small ? base->heap
                    : panvk_priv_mem_dev_addr(dev->pre_rast.heap_state),
      .out_draws = base->draw_cmd,
      .tcs_buffer = tcs_out,
      .counts = counts,
      .vertex_counts = counts + patches * sizeof(uint32_t),
      .tcs_per_vertex_outputs = tcs->per_vertex_outputs,
      .input_patch_size = patch_size,
      .output_patch_size = tcs->tcs_vertices_out,
      .tcs_patch_constants = tcs->tcs_patch_outputs,
      .patches_per_instance = draw->patches,
      .tcs_stride_el = tcs->tcs_stride_B / 4,
      .nr_patches = patches,
      .partitioning = translate_spacing(tes->spacing),
      .points_mode = tes->points,
      .isolines = tes->mode == TESS_PRIMITIVE_ISOLINES,
      .triangles = tes->mode == TESS_PRIMITIVE_TRIANGLES,
   };

   panvk_per_arch(cmd_fill_sw_vs_params)(cmdbuf, api, vs_out, &data->vs);

   base->prepare_descs = prepare_tess_descs;
   base->launch = launch_tess;
   base->max_jobs = 13;

   /* A geometry shader counts what it makes of them */
   draw->count_prims = !before_gs;
   base->prim = tes->points                             ? MESA_PRIM_POINTS
                : tes->mode == TESS_PRIMITIVE_ISOLINES  ? MESA_PRIM_LINES
                                                        : MESA_PRIM_TRIANGLES;

   const bool flip =
      tes->ccw ^
      (dyns->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);

   if (before_gs) {
      const uint32_t wg_size[3] = {PANVK_SW_VS_LOCAL_SIZE, 1, 1};

      poly_vertex_params_init(&data->tes.poly, modes.per_vertex_outputs,
                              wg_size);
      draw->tes_params = mem.gpu + offsetof(struct panvk_tess_data, tes);
      draw->flip_winding = flip;
   } else {
      base->flip_front_face = flip;
   }

   if (small) {
      base->index_buffer =
         panvk_per_arch(cmd_alloc_pre_rast_heap)(cmdbuf, base);
      if (!base->index_buffer)
         goto oom;
      data->heap = (struct poly_heap){
         .base = base->index_buffer,
         .size = base->heap_B,
      };
   }

   return true;

oom:
   panvk_pool_free_mem(&base->loop);
   vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return false;
}

static VkResult
prepare_tess_descs(struct panvk_cmd_buffer *cmdbuf,
                   struct panvk_pre_rast_draw *base)
{
   struct panvk_tess_draw *draw =
      container_of(base, struct panvk_tess_draw, base);
   VkResult result = VK_SUCCESS;

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, TCS))
      result = panvk_per_arch(cmd_prepare_pre_rast_descs)(
         cmdbuf, &cmdbuf->state.gfx.tcs.shader->desc_info,
         &cmdbuf->state.gfx.tcs.desc, &draw->tcs_copy_desc);

   if (result == VK_SUCCESS &&
       (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, TES)))
      result = panvk_per_arch(cmd_prepare_pre_rast_descs)(
         cmdbuf, &cmdbuf->state.gfx.tes.shader->desc_info,
         &cmdbuf->state.gfx.tes.desc, &draw->tes_copy_desc);

   return result;
}

/* A job must not be prefetched before the setup kernel has patched it */
static enum panlib_barrier
tess_barrier(const struct panvk_tess_draw *draw)
{
   return draw->base.api.indirect_cmd ? PANLIB_BARRIER_JM_SUPPRESS_PREFETCH
                                      : PANLIB_BARRIER_NONE;
}

static unsigned
tessellate(struct panvk_cmd_buffer *cmdbuf, const struct panvk_tess_draw *draw,
           enum poly_tess_mode mode, unsigned dep1, unsigned dep2,
           uint64_t *job_addr)
{
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panvk_pre_rast_draw *base = &draw->base;
   const uint32_t patches = draw->patches * base->api.instance_count;
   const uint64_t loop = panvk_priv_mem_check_alloc(base->loop)
                            ? panvk_priv_mem_dev_addr(base->loop)
                            : 0;
   struct panlib_precomp_grid grid =
      panlib_1d_with_jm_deps(DIV_ROUND_UP(patches, 8), dep1, dep2);
   enum panlib_barrier barrier = tess_barrier(draw);

   switch (tess_modes(cmdbuf).mode) {
   case TESS_PRIMITIVE_ISOLINES:
      panlib_tess_isoline(&ctx, grid, barrier, draw->tess_params, loop, mode);
      break;
   case TESS_PRIMITIVE_TRIANGLES:
      panlib_tess_tri(&ctx, grid, barrier, draw->tess_params, loop, mode);
      break;
   default:
      panlib_tess_quad(&ctx, grid, barrier, draw->tess_params, loop, mode);
      break;
   }

   *job_addr = ctx.job.gpu;
   return cmdbuf->cur_batch->vtc_jc.job_index;
}

/* What the jobs of the passes need from the jobs of the patches */
struct tess_jobs {
   struct panvk_stage_dispatch vs, tcs;
   uint64_t count_job;
   unsigned last;
   unsigned tes_copy_job;
};

/* The jobs of the patches: vertex shader, control shader, the sizes of the
 * tessellator, and the plan of a draw that is done in parts. In such a draw
 * this batch always runs, so it has all descriptor copies.
 */
static bool
launch_patches(struct panvk_cmd_buffer *cmdbuf,
               const struct panvk_tess_draw *draw, uint64_t vs_attribs,
               uint64_t vs_attrib_bufs, const struct pan_ptr *vs_copy_desc,
               const struct pan_ptr *gs_copy_desc,
               const struct pan_ptr *fs_copy_desc, struct tess_jobs *jobs)
{
   const struct panvk_pre_rast_draw *base = &draw->base;
   const struct panvk_api_draw *api = &base->api;
   const struct panvk_shader_desc_state *tcs_desc = &cmdbuf->state.gfx.tcs.desc;
   const bool parts = panvk_priv_mem_check_alloc(base->loop);
   const uint64_t loop = parts ? panvk_priv_mem_dev_addr(base->loop) : 0;
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   cmdbuf->state.gfx.sysvals.poly.vertex_params = base->vertex_params;
   cmdbuf->state.gfx.sysvals.poly.tess_params = draw->tess_params;

   unsigned vs_copy_job =
      panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch, vs_copy_desc);
   const unsigned tcs_copy_job = panvk_per_arch(cmd_add_copy_desc_job)(
      cmdbuf->cur_batch, &draw->tcs_copy_desc);

   jobs->tes_copy_job = panvk_per_arch(cmd_add_copy_desc_job)(
      cmdbuf->cur_batch, &draw->tes_copy_desc);
   if (gs_copy_desc)
      panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch, gs_copy_desc);
   panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch, fs_copy_desc);

   if (parts) {
      const uint32_t index_size = api->index_size;

      panlib_tess_setup(
         &ctx, panlib_1d_with_jm_deps(1, vs_copy_job, 0),
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, api->indirect_cmd,
         draw->tess_params, base->vertex_params, cmdbuf->state.gfx.ib.dev_addr,
         index_size ? cmdbuf->state.gfx.ib.size / index_size : 0, index_size,
         loop, draw->targets);
      vs_copy_job = cmdbuf->cur_batch->vtc_jc.job_index;
   }

   jobs->vs = (struct panvk_stage_dispatch){
      .shader = get_vs_variant(cmdbuf),
      .desc = &cmdbuf->state.gfx.vs.desc,
      .attributes = vs_attribs,
      .attribute_bufs = vs_attrib_bufs,
      .count_x = DIV_ROUND_UP(api->vertex_count, PANVK_SW_VS_LOCAL_SIZE),
      .count_y = api->instance_count,
      .dep1 = vs_copy_job,
      .patched = parts,
   };
   jobs->tcs = (struct panvk_stage_dispatch){
      .shader = panvk_shader_only_variant(cmdbuf->state.gfx.tcs.shader),
      .desc = tcs_desc,
      .attributes = tcs_desc->img_attrib_table,
      .attribute_bufs = tcs_desc->tables[PANVK_BIFROST_DESC_TABLE_IMG],
      .count_x = draw->patches,
      .count_y = api->instance_count,
      .dep2 = tcs_copy_job,
      .patched = parts,
   };

   unsigned job = panvk_per_arch(cmd_dispatch_stage)(cmdbuf, &jobs->vs);

   if (job == PANVK_JOB_ERROR)
      return false;

   jobs->tcs.dep1 = job;
   job = panvk_per_arch(cmd_dispatch_stage)(cmdbuf, &jobs->tcs);
   if (job == PANVK_JOB_ERROR)
      return false;

   jobs->last = tessellate(cmdbuf, draw, POLY_TESS_MODE_COUNT, job, 0,
                           &jobs->count_job);

   if (parts) {
      panlib_tess_plan(&ctx, panlib_1d_with_jm_deps(1, jobs->last, 0),
                       PANLIB_BARRIER_NONE, draw->tess_params, loop);
      if (draw->count_prims)
         panvk_per_arch(cmd_count_tess_prims)(
            cmdbuf, draw->tess_params, mesa_vertices_per_prim(base->prim),
            cmdbuf->cur_batch->vtc_jc.job_index);
   }

   return true;
}

/* The jobs of a pass, up to the tessellator. Returns the ID of the last one. */
static unsigned
launch_pass(struct panvk_cmd_buffer *cmdbuf, const struct panvk_tess_draw *draw,
            const struct tess_jobs *jobs)
{
   const struct panvk_pre_rast_draw *base = &draw->base;
   const bool parts = panvk_priv_mem_check_alloc(base->loop);
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint64_t emit_job;

   if (parts) {
      panlib_tess_pass(&ctx, panlib_1d(1),
                       PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->tess_params,
                       panvk_priv_mem_dev_addr(base->loop), base->index_range,
                       draw->targets);
   } else {
      panlib_prefix_sum_tess(&ctx, panlib_1d_with_jm_deps(1, jobs->last, 0),
                             PANLIB_BARRIER_NONE, draw->tess_params,
                             base->index_range);
   }

   const unsigned pass_job = cmdbuf->cur_batch->vtc_jc.job_index;

   if (!parts && draw->count_prims)
      panvk_per_arch(cmd_count_tess_prims)(
         cmdbuf, draw->tess_params, mesa_vertices_per_prim(base->prim),
         pass_job);

   const unsigned job = tessellate(cmdbuf, draw, POLY_TESS_MODE_WITH_COUNTS,
                                   pass_job,
                                   parts ? 0 : jobs->tes_copy_job, &emit_job);

   if (parts) {
      *draw->targets_cpu = (struct panlib_tess_targets){
         .vs_job = jobs->vs.job,
         .tcs_job = jobs->tcs.job,
         .count_job = jobs->count_job,
         .emit_job = emit_job,
      };
      panvk_per_arch(sw_vs_id_addresses)(&jobs->vs,
                                         &draw->targets_cpu->first_vertex,
                                         &draw->targets_cpu->base_instance);
   }

   return job;
}

/* All jobs before the draw. For a draw that is done in parts, the jobs up to
 * the plan go to a batch of their own, which is put before the current one.
 */
static unsigned
launch_tess(struct panvk_cmd_buffer *cmdbuf,
            const struct panvk_pre_rast_draw *base, uint64_t vs_attribs,
            uint64_t vs_attrib_bufs, const struct pan_ptr *vs_copy_desc,
            const struct pan_ptr *fs_copy_desc, UNUSED uint32_t layer_count)
{
   const struct panvk_tess_draw *draw =
      container_of(base, struct panvk_tess_draw, base);
   struct panvk_batch *draw_batch = cmdbuf->cur_batch;
   const bool parts = panvk_priv_mem_check_alloc(base->loop);
   struct tess_jobs jobs = {0};

   if (parts && !panvk_per_arch(cmd_begin_part_batch)(cmdbuf, base->loop, true))
      return 0;

   const bool ok =
      launch_patches(cmdbuf, draw, vs_attribs, vs_attrib_bufs, vs_copy_desc,
                     NULL, fs_copy_desc, &jobs);

   if (parts)
      panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);

   return ok ? launch_pass(cmdbuf, draw, &jobs) : 0;
}

bool
panvk_per_arch(cmd_launch_tess_before_gs)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_tess_draw *draw,
   uint64_t vs_attribs, uint64_t vs_attrib_bufs,
   const struct pan_ptr *vs_copy_desc, const struct pan_ptr *gs_copy_desc,
   const struct pan_ptr *fs_copy_desc)
{
   const struct panvk_shader_desc_state *tes_desc = &cmdbuf->state.gfx.tes.desc;
   struct panvk_batch *draw_batch = cmdbuf->cur_batch;
   struct tess_jobs jobs = {0};

   if (!panvk_per_arch(cmd_begin_part_batch)(cmdbuf, draw->base.loop, true))
      return false;

   cmdbuf->cur_batch->pre_rast.nested = true;

   const bool ok =
      launch_patches(cmdbuf, draw, vs_attribs, vs_attrib_bufs, vs_copy_desc,
                     gs_copy_desc, fs_copy_desc, &jobs);

   panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);

   if (!ok || !panvk_per_arch(cmd_begin_pass_batch)(cmdbuf))
      return false;

   cmdbuf->state.gfx.sysvals.poly.vertex_params = draw->tes_params;

   struct panvk_stage_dispatch tes = {
      .shader = panvk_sw_tes_variant(cmdbuf->state.gfx.tes.shader),
      .desc = tes_desc,
      .attributes = tes_desc->img_attrib_table,
      .attribute_bufs = tes_desc->tables[PANVK_BIFROST_DESC_TABLE_IMG],
      .count_x = 1,
      .count_y = 1,
      .dep1 = launch_pass(cmdbuf, draw, &jobs),
      .patched = true,
   };
   const unsigned job = panvk_per_arch(cmd_dispatch_stage)(cmdbuf, &tes);

   panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);

   draw->targets_cpu->tes_job = tes.job;
   draw->targets_cpu->tes_params = draw->tes_params;

   return job != PANVK_JOB_ERROR;
}
