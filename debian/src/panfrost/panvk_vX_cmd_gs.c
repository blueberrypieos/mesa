/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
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

#include "util/log.h"
#include "draw_helper.h"
#include "pan_encoder.h"
#include "jm_geometry.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

#include <math.h>

/* The last entry is for viewports that are not set */
#define VIEWPORT_ENTRIES (PANLIB_GS_MAX_VIEWPORTS + 1)

/* Memory of one draw. The GPU writes to it if the draw is done in parts. */
struct panvk_gs_data {
   struct panlib_gs_params gs;
   struct panvk_sw_vs_params vs;
   struct libpan_draw_helper_index_min_max_result index_range;
   struct panlib_gs_targets targets;
   struct panlib_gs_views views;

   /* Of the parts behind tessellation */
   struct poly_heap heap;
};

/* The most primitives in a part. The plan kernel runs in one thread. */
#define MAX_PART_PRIMS (64 << 10)

/* The most indices that the setup kernel reads for a part */
#define MAX_PART_INDICES (256 << 10)

/* The heap range of a draw */
struct gs_heap_layout {
   uint64_t vs_out;
   uint64_t vertex_out;
   uint64_t words;
   uint64_t counts;
   uint64_t sums;
   uint64_t map;
   uint64_t indices;
   uint64_t varyings;
   uint64_t stream_sums;
   uint64_t size;
};

/* A draw without a geometry shader that captures its input primitives */
static const struct panvk_gs_info capture_info = {
   .shape = PANVK_GS_SHAPE_STATIC,
   .output_prim = MESA_PRIM_POINTS,
   .stream_mask = 1,
   .count_words = 1,
};

/* Has no code, so that it is not run */
static const struct panvk_shader_variant no_shader;

/* The shader before the geometry shader. It runs only if its output is used. */
static const struct panvk_shader_variant *
input_shader(const struct panvk_cmd_buffer *cmdbuf,
             const struct panvk_gs_draw *draw)
{
   return draw->count_only ? &no_shader : get_vs_variant(cmdbuf);
}

static uint32_t
input_stride(const struct panvk_cmd_buffer *cmdbuf,
             const struct panvk_gs_draw *draw)
{
   if (draw->count_only)
      return 0;

   return util_bitcount64(
             cmdbuf->state.gfx.vs.shader->tess.per_vertex_outputs) *
          16;
}

static uint32_t
main_cost(const struct panvk_shader *gs)
{
   return gs ? panvk_per_arch(shader_cost)(panvk_main_gs_variant(gs)) : 1;
}

/* Vertices of a primitive, not the ones for adjacency */
static uint32_t
captured_vertices(enum mesa_prim topology)
{
   switch (topology) {
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return 2;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return 3;
   default:
      return mesa_vertices_per_prim(topology);
   }
}

/* Primitives that every input primitive gives with constant output */
static uint32_t
constant_prims(const struct panvk_gs_info *info)
{
   const uint32_t vertices = mesa_vertices_per_prim(info->output_prim);
   uint32_t strip = 0, prims = 0;

   if (info->shape != PANVK_GS_SHAPE_STATIC)
      return 0;

   if (!info->static_indices)
      return info->static_vertices - MIN2(info->static_vertices, vertices - 1);

   for (unsigned i = 0; i < info->static_indices; i++) {
      strip = info->static_index[i] == 0xff ? 0 : strip + 1;
      prims += strip >= vertices;
   }

   return prims;
}

/* The most that a draw can rasterise */
struct gs_output_size {
   uint64_t vertices;
   uint64_t indices;
};

static uint64_t
add_range(struct gs_heap_layout *layout, uint64_t size)
{
   const uint64_t offset = layout->size;

   layout->size += align64(size, 64);
   return offset;
}

static bool
is_dynamic(const struct panvk_gs_info *info)
{
   return info->shape == PANVK_GS_SHAPE_DYNAMIC;
}

/* Whether each primitive has its own entries in the vertex map */
static bool
split_vertices(const struct panvk_gs_info *info)
{
   return info->writes_layer || info->writes_viewport ||
          info->output_prim == MESA_PRIM_POINTS;
}

static struct gs_output_size
max_output_size(const struct panvk_gs_info *info, uint64_t prims)
{
   const uint32_t prim_vertices = mesa_vertices_per_prim(info->output_prim);

   if (!is_dynamic(info)) {
      return (struct gs_output_size){
         .vertices = prims * info->static_vertices,
         .indices = prims * info->static_vertices * prim_vertices,
      };
   }

   const uint32_t output_prims =
      info->slots >= prim_vertices ? info->slots - (prim_vertices - 1) : 0;
   const uint64_t indices = prims * output_prims * prim_vertices;

   return (struct gs_output_size){
      .vertices = split_vertices(info) ? indices : prims * info->slots,
      .indices = indices,
   };
}

static struct gs_heap_layout
get_heap_layout(const struct panvk_cmd_buffer *cmdbuf,
                const struct panvk_gs_draw *draw,
                const struct panvk_gs_info *info, uint64_t vertices,
                uint64_t prims, const struct gs_output_size *output,
                bool no_raster, uint32_t layer_count)
{
   const uint64_t slots = prims * info->slots;
   struct gs_heap_layout layout = {0};

   layout.vs_out =
      add_range(&layout, vertices * input_stride(cmdbuf, draw) +
                            PANLIB_GS_VS_EXTRA_B);
   layout.vertex_out = add_range(
      &layout, slots * util_bitcount64(info->per_vertex_outputs) * 16);

   if (is_dynamic(info)) {
      layout.words = add_range(&layout, slots * sizeof(uint32_t));
      layout.counts =
         add_range(&layout, prims * info->count_words * sizeof(uint32_t));
      if (draw->feedback.copy)
         layout.stream_sums =
            add_range(&layout, prims * PANVK_FEEDBACK_STREAMS * sizeof(uint32_t));
   }

   if (is_dynamic(info) && !no_raster) {
      uint32_t stride_B, extra_B;

      panvk_per_arch(cmd_pre_rast_varying_size)(cmdbuf, layer_count, &stride_B,
                                                &extra_B);
      layout.sums = add_range(&layout, prims * 2 * sizeof(uint32_t));
      layout.map = add_range(
         &layout, output->vertices * sizeof(struct panlib_gs_map_entry));
      layout.indices = add_range(&layout, output->indices * sizeof(uint32_t));
      layout.varyings =
         add_range(&layout, output->vertices * stride_B + extra_B +
                               PANVK_PRE_RAST_EXTRA_B);
   }

   return layout;
}

struct pixel_rect {
   float min_x, min_y, max_x, max_y;
};

/* The pixels that a draw to a viewport can change, or some more */
static struct pixel_rect
viewport_rect(const struct vk_viewport_state *vp, uint32_t index)
{
   const VkViewport *view = &vp->viewports[index];
   const VkRect2D *scissor = &vp->scissors[index];
   const float end_y = view->y + view->height;

   return (struct pixel_rect){
      .min_x = MAX2(floorf(view->x), scissor->offset.x),
      .min_y = MAX2(floorf(MIN2(view->y, end_y)), scissor->offset.y),
      .max_x = MIN2(ceilf(view->x + view->width),
                    (float)scissor->offset.x + scissor->extent.width),
      .max_y = MIN2(ceilf(MAX2(view->y, end_y)),
                    (float)scissor->offset.y + scissor->extent.height),
   };
}

/* Transforms of the viewports. A primitive with another one, or with one that
 * has no pixels, is not drawn.
 */
static uint64_t
emit_viewports(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   struct pan_ptr ptr = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, VIEWPORT_ENTRIES * sizeof(struct panlib_gs_viewport), 16);
   struct panlib_gs_viewport *viewports = ptr.cpu;

   if (!ptr.gpu)
      return 0;

   for (unsigned i = 0; i < VIEWPORT_ENTRIES; i++) {
      viewports[i] = (struct panlib_gs_viewport){
         .offset = {INFINITY, INFINITY, INFINITY},
      };

      if (i >= dyns->vp.viewport_count)
         continue;

      const struct pixel_rect rect = viewport_rect(&dyns->vp, i);

      if (rect.min_x < rect.max_x && rect.min_y < rect.max_y) {
         const struct panvk_viewport_transform transform =
            panvk_per_arch(viewport_transform)(dyns, i);

         for (unsigned c = 0; c < 3; c++) {
            viewports[i].scale[c] = transform.scale[c];
            viewports[i].offset[c] = transform.offset[c];
         }
      }
   }

   return ptr.gpu;
}

/* An empty rectangle still has one pixel in the descriptor of the viewport */
static bool
viewports_separate(const struct vk_viewport_state *vp)
{
   for (uint32_t a = 0; a < vp->viewport_count; a++) {
      const struct pixel_rect ra = viewport_rect(vp, a);

      for (uint32_t b = 0; b < a; b++) {
         const struct pixel_rect rb = viewport_rect(vp, b);

         if (ra.min_x < MAX2(rb.max_x, rb.min_x + 1) &&
             rb.min_x < MAX2(ra.max_x, ra.min_x + 1) &&
             ra.min_y < MAX2(rb.max_y, rb.min_y + 1) &&
             rb.min_y < MAX2(ra.max_y, ra.min_y + 1))
            return false;
      }
   }

   return true;
}

static VkResult
prepare_gs_descs(struct panvk_cmd_buffer *cmdbuf,
                 struct panvk_pre_rast_draw *base)
{
   struct panvk_gs_draw *draw = container_of(base, struct panvk_gs_draw, base);

   if (draw->tess) {
      struct panvk_pre_rast_draw *tess = &draw->tess->base;
      VkResult result = tess->prepare_descs(cmdbuf, tess);

      if (result != VK_SUCCESS)
         return result;
   }

   if (draw->capture ||
       (!gfx_state_dirty(cmdbuf, DESC_STATE) && !gfx_state_dirty(cmdbuf, GS)))
      return VK_SUCCESS;

   return panvk_per_arch(cmd_prepare_pre_rast_descs)(
      cmdbuf, &cmdbuf->state.gfx.gs.shader->desc_info,
      &cmdbuf->state.gfx.gs.desc, &draw->gs_copy_desc);
}

/* All jobs before the draw. For a draw that is done in parts, the jobs up to
 * the plan go to a batch of their own, which is put before the current one.
 * That batch always runs, so it has all descriptor copies. The batches of the
 * tessellator come before it, and the copies are in the first one.
 */
static unsigned
launch_gs(struct panvk_cmd_buffer *cmdbuf,
          const struct panvk_pre_rast_draw *base, uint64_t vs_attribs,
          uint64_t vs_attrib_bufs, const struct pan_ptr *vs_copy_desc,
          const struct pan_ptr *fs_copy_desc, uint32_t layer_count)
{
   const struct panvk_gs_draw *draw =
      container_of(base, struct panvk_gs_draw, base);
   const struct panvk_api_draw *api = &base->api;
   const struct panvk_shader_desc_state *gs_desc = &cmdbuf->state.gfx.gs.desc;
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const bool dynamic = gs && is_dynamic(&gs->gs);
   struct panvk_batch *draw_batch = cmdbuf->cur_batch;
   const bool parts = panvk_priv_mem_check_alloc(base->loop);
   const uint64_t loop = parts ? panvk_priv_mem_dev_addr(base->loop) : 0;

   if (draw->tess && !panvk_per_arch(cmd_launch_tess_before_gs)(
                        cmdbuf, draw->tess, vs_attribs, vs_attrib_bufs,
                        vs_copy_desc, &draw->gs_copy_desc, fs_copy_desc))
      goto fail;

   cmdbuf->state.gfx.sysvals.poly.vertex_params = base->vertex_params;
   cmdbuf->state.gfx.sysvals.poly.geometry_params = draw->gs_params;

   if (base->views)
      draw->views_cpu->descs = cmdbuf->state.gfx.vpd;

   if (parts && !panvk_per_arch(cmd_begin_part_batch)(cmdbuf, base->loop,
                                                      !base->no_raster))
      goto fail;

   /* The heap range belongs to this batch */
   assert(parts || draw_batch->pre_rast.heap_B >= base->heap_B);

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   unsigned vs_dep = 0, gs_copy_job = 0;

   if (!draw->tess) {
      vs_dep =
         panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch, vs_copy_desc);
      gs_copy_job = panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch,
                                                          &draw->gs_copy_desc);
      panvk_per_arch(cmd_add_copy_desc_job)(cmdbuf->cur_batch, fs_copy_desc);
   }

   if (draw->tess) {
      panlib_gs_setup_tess(&ctx, panlib_1d(1),
                           PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                           draw->tess->base.draw_cmd,
                           draw->tess->base.index_range, draw->gs_params,
                           draw->part_heap, loop, draw->targets);
      vs_dep = cmdbuf->cur_batch->vtc_jc.job_index;
   } else if (parts) {
      const uint32_t index_size = api->index_size;

      panlib_gs_setup(
         &ctx, panlib_1d_with_jm_deps(1, vs_dep, 0),
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, api->indirect_cmd,
         draw->gs_params, base->vertex_params,
         draw->part_heap, cmdbuf->state.gfx.ib.dev_addr,
         index_size ? cmdbuf->state.gfx.ib.size / index_size : 0, index_size,
         loop, draw->targets);
      vs_dep = cmdbuf->cur_batch->vtc_jc.job_index;
   }

   struct panvk_stage_dispatch vs_dispatch = {
      .shader = input_shader(cmdbuf, draw),
      .desc = &cmdbuf->state.gfx.vs.desc,
      .attributes = vs_attribs,
      .attribute_bufs = vs_attrib_bufs,
      .count_x =
         parts ? 1 : DIV_ROUND_UP(api->vertex_count, PANVK_SW_VS_LOCAL_SIZE),
      .count_y = parts ? 1 : api->instance_count,
      .dep1 = vs_dep,
      .patched = parts,
   };
   struct panvk_stage_dispatch gs_dispatch = {
      .shader = gs ? panvk_main_gs_variant(gs) : &no_shader,
      .desc = gs_desc,
      .attributes = gs_desc->img_attrib_table,
      .attribute_bufs = gs_desc->tables[PANVK_BIFROST_DESC_TABLE_IMG],
      .count_x = parts ? 1 : DIV_ROUND_UP(draw->prims, PANVK_GS_LOCAL_SIZE),
      .count_y = parts ? 1 : api->instance_count,
      .dep2 = gs_copy_job,
      .patched = parts,
   };

   /* The evaluation shader has run in the batch of the tessellator */
   unsigned job = draw->tess
                     ? vs_dep
                     : panvk_per_arch(cmd_dispatch_stage)(cmdbuf, &vs_dispatch);

   if (job != PANVK_JOB_ERROR) {
      gs_dispatch.dep1 = job;
      job = panvk_per_arch(cmd_dispatch_stage)(cmdbuf, &gs_dispatch);
   }

   if (job != PANVK_JOB_ERROR) {
      const uint64_t feedback_job = panvk_per_arch(cmd_add_feedback)(
         cmdbuf, &draw->feedback, draw->gs_params,
         draw->prims * api->instance_count, parts, job);

      if (parts)
         draw->targets_cpu->feedback_job = feedback_job;
   }

   if (parts) {
      if (job != PANVK_JOB_ERROR && dynamic && !base->no_raster)
         panlib_gs_plan_part(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                             PANLIB_BARRIER_NONE, draw->gs_params, loop);

      panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);
   }

   if (job == PANVK_JOB_ERROR)
      goto fail;

   if (parts) {
      uint64_t emit_job = 0;

      if (!base->no_raster) {
         panlib_gs_pass(&ctx, panlib_1d(1), PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                        draw->gs_params, loop, base->draw_cmd,
                        base->index_range, draw->targets);
         job = draw_batch->vtc_jc.job_index;
      }

      if (dynamic && !base->no_raster) {
         panlib_gs_emit(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                        PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->gs_params, 0,
                        loop);
         emit_job = ctx.job.gpu;
         job = draw_batch->vtc_jc.job_index;
      }

      if (base->views) {
         panlib_gs_views(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->gs_params,
                         base->views, 0, loop, base->index_range);
         job = draw_batch->vtc_jc.job_index;
      }

      *draw->targets_cpu = (struct panlib_gs_targets){
         .vs_job = vs_dispatch.job,
         .gs_job = gs_dispatch.job,
         .emit_job = emit_job,
         .feedback_job = draw->targets_cpu->feedback_job,
      };
      panvk_per_arch(sw_vs_id_addresses)(&vs_dispatch,
                                         &draw->targets_cpu->first_vertex,
                                         &draw->targets_cpu->base_instance);
   } else if (dynamic && !base->no_raster) {
      panlib_gs_plan(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                     PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->gs_params,
                     draw->jobs, base->nr_jobs);
      job = draw_batch->vtc_jc.job_index;
      panlib_gs_emit(
         &ctx,
         panlib_1d_with_jm_deps(
            DIV_ROUND_UP(draw->prims * api->instance_count, 8), job, 0),
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->gs_params,
         base->index_buffer, 0);
      job = draw_batch->vtc_jc.job_index;

      if (base->views) {
         panlib_gs_views(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->gs_params,
                         base->views, base->index_buffer, 0, 0);
         job = draw_batch->vtc_jc.job_index;
         panlib_gs_view_jobs(&ctx, panlib_1d_with_jm_deps(layer_count, job, 0),
                             PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, base->views,
                             base->view_jobs_gpu);
         job = draw_batch->vtc_jc.job_index;
      }
   }

   return job;

fail:
   vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return 0;
}

/* Vertex shader invocations for each primitive of a large draw */
static uint32_t
vertices_per_prim(enum mesa_prim topology, bool restart)
{
   switch (topology) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      if (!restart)
         return topology == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY ? 2 : 1;
      FALLTHROUGH;
   default:
      return mesa_vertices_per_prim(topology);
   }
}

/* Limits of the parts and passes of a draw. max_prims is zero if the heap has
 * no room for a primitive.
 */
static struct panlib_gs_loop
init_loop(const struct panvk_cmd_buffer *cmdbuf,
          const struct panvk_gs_draw *draw, const struct panvk_gs_info *info,
          enum mesa_prim topology, bool restart, uint32_t layer_count,
          uint32_t forced_prims, bool tess, uint64_t heap_B)
{
   const struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_pre_rast_draw *base = &draw->base;
   const uint32_t cores = panvk_per_arch(core_count)(dev);
   const bool unroll = restart || topology == MESA_PRIM_TRIANGLE_FAN;
   const uint32_t input_vertices = mesa_vertices_per_prim(topology);

   /* Behind tessellation the vertices are not in the memory of the parts */
   const uint32_t vs_stride_B = tess ? 0 : input_stride(cmdbuf, draw);
   const uint32_t vs_cost =
      tess ? 0
           : vertices_per_prim(topology, restart) *
                panvk_per_arch(shader_cost)(input_shader(cmdbuf, draw));

   /* What the setup kernel allocates for a vertex and for a primitive */
   const uint32_t vertex_B = vs_stride_B + (unroll ? 2 * sizeof(uint32_t) : 0);
   const uint32_t streams = draw->feedback.copy ? PANVK_FEEDBACK_STREAMS : 0;
   const uint32_t prim_sums_B =
      (info->count_words + 2 + streams) * sizeof(uint32_t);
   const uint64_t prim_B =
      input_vertices * vertex_B + prim_sums_B +
      (uint64_t)info->slots *
         (util_bitcount64(info->per_vertex_outputs) * 16 + sizeof(uint32_t));
   const uint32_t part_B = PANLIB_GS_EXTRA_VERTICES * vertex_B +
                           PANLIB_GS_VS_EXTRA_B + 3 * prim_sums_B +
                           PANLIB_GS_PART_ALLOCS * 2 * PANLIB_GS_HEAP_ALIGN;
   const uint64_t prim_cost =
      vs_cost + main_cost(cmdbuf->state.gfx.gs.shader);

   /* Only if there was too little memory for the full heap */
   if (prim_B + part_B >= heap_B)
      return (struct panlib_gs_loop){0};

   struct panlib_gs_loop loop = {
      .part.max_heap_B = dev->pre_rast.max_pass_B - PANVK_PRE_RAST_EXTRA_B,
      .max_prims = CLAMP(MIN2((heap_B - part_B - 1) / prim_B,
                              PANVK_PART_INVOCATIONS * cores / prim_cost),
                         1, MAX_PART_PRIMS),
      .max_indices = MAX_PART_INDICES,
      .unroll = unroll,
      .restart = restart,
      .vs_stride_B = vs_stride_B,
      .no_raster = base->no_raster,
      .layers = 1,
      .pass_layers = 1,
   };

   if (forced_prims)
      loop.max_prims = MIN2(loop.max_prims, forced_prims);

   if (base->no_raster)
      return loop;

   /* The largest primitive decides how many layers a pass can have */
   const uint32_t vertex_limit =
      forced_prims
         ? forced_prims
         : MAX2(PANVK_PASS_VERTICES * cores /
                   panvk_per_arch(shader_cost)(get_hw_vs(cmdbuf)),
                1);
   const struct gs_output_size output = max_output_size(info, 1);
   uint32_t padded = info->static_vertices;
   uint32_t stride_B, extra_B;

   if (get_hw_vs(cmdbuf)->info.vs.idvs)
      padded = ALIGN_POT(padded, 4);
   padded = pan_padded_vertex_count(padded);

   const uint32_t vertices = is_dynamic(info) ? output.vertices : padded;
   const uint32_t lists_B =
      is_dynamic(info)
         ? output.indices * sizeof(uint32_t) +
              output.vertices * sizeof(struct panlib_gs_map_entry) +
              2 * PANLIB_GS_HEAP_ALIGN
         : 0;

   panvk_per_arch(cmd_pre_rast_varying_size)(cmdbuf, 1, &stride_B, &extra_B);

   const uint64_t layer_B = (uint64_t)vertices * stride_B + extra_B;

   loop.layers = MAX2(layer_count, 1);
   loop.pass_layers =
      CLAMP(MIN2((loop.part.max_heap_B - lists_B) / layer_B,
                 vertex_limit / vertices),
            1, loop.layers);
   loop.max_vertices = MAX2(vertex_limit / loop.pass_layers, 1);
   loop.varying_stride_B = stride_B * loop.pass_layers;
   loop.varying_extra_B = extra_B * loop.pass_layers;
   loop.part.pass_min_B = lists_B + layer_B * loop.pass_layers;

   if (!is_dynamic(info)) {
      loop.static_indices =
         info->static_indices ? info->static_indices : info->static_vertices;
      loop.static_vertices = info->static_vertices;
      loop.static_padded = padded;
      loop.static_prims =
         MAX2(loop.max_vertices / padded, 1);
      if (loop.varying_stride_B)
         loop.static_prims =
            CLAMP((loop.part.max_heap_B - loop.varying_extra_B) /
                     ((uint64_t)padded * loop.varying_stride_B),
                  1, loop.static_prims);
   }

   return loop;
}

/* The index buffer of a primitive with constant output. A single strip needs
 * one only in a draw that is done in parts.
 */
static uint64_t
emit_static_indices(struct panvk_cmd_buffer *cmdbuf,
                    const struct panvk_gs_info *info, uint32_t count)
{
   struct pan_ptr ptr = panvk_cmd_alloc_dev_mem(cmdbuf, desc, count, 64);
   uint8_t *indices = ptr.cpu;

   if (!ptr.gpu)
      return 0;

   for (uint32_t i = 0; i < count; i++)
      indices[i] = info->static_indices ? info->static_index[i] : i;

   return ptr.gpu;
}

bool
panvk_per_arch(cmd_init_gs_draw)(struct panvk_cmd_buffer *cmdbuf,
                                 struct panvk_gs_draw *draw,
                                 uint32_t layer_count)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_instance *instance =
      to_panvk_instance(dev->vk.physical->instance);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   struct panvk_pre_rast_draw *base = &draw->base;
   struct panvk_api_draw *api = &base->api;
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct panvk_gs_info *info = gs ? &gs->gs : &capture_info;
   const struct panvk_shader_variant *rast = get_hw_vs(cmdbuf);
   const struct panvk_tess_draw *tess = draw->tess;
   const enum mesa_prim topology =
      tess ? tess->base.prim : panvk_get_client_prim(cmdbuf);
   const bool restart =
      !tess && api->index_size && dyns->ia.primitive_restart_enable;
   const uint32_t forced_prims = instance->drirc.misc.geometry_part_prims;

   base->no_raster = !panvk_priv_mem_check_alloc(rast->rsd) ||
                     !max_output_size(info, 1).indices ||
                     dyns->rs.rasterizer_discard_enable;

   /* The number of primitives of an indirect draw, of one with primitive
    * restart and of patches is not known.
    */
   const bool known = !api->indirect_cmd && !restart && !tess;

   if (known)
      draw->prims = u_decomposed_prims_for_vertices(topology, api->vertex_count);

   const uint64_t prims = (uint64_t)draw->prims * api->instance_count;
   const uint64_t vertices = (uint64_t)api->vertex_count * api->instance_count;

   if (known && !prims)
      return false;

   struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panvk_gs_data), 64);
   if (!mem.gpu)
      goto oom;

   struct panvk_gs_data *data = mem.cpu;

   memset(data, 0, sizeof(*data));
   base->vertex_params =
      tess ? tess->tes_params : mem.gpu + offsetof(struct panvk_gs_data, vs);

   const struct panvk_shader *last = gs     ? gs
                                     : tess ? cmdbuf->state.gfx.tes.shader
                                            : cmdbuf->state.gfx.vs.shader;
   const struct panvk_feedback_source source = {
      .info = last->feedback,
      .output_vertices =
         gs ? mesa_vertices_per_prim(info->output_prim)
            : captured_vertices(topology),
      .prims_per_input = gs ? constant_prims(info) : 1,
      .counted = gs && is_dynamic(info),
      .vertices = gs ? 0 : base->vertex_params,
      .vertex_stride_B =
         gs ? 0 : util_bitcount64(last->tess.per_vertex_outputs) * 16,

      /* The tessellator counts them in the ordinary draw */
      .count_prims = gs || !tess,
   };

   if (!panvk_per_arch(cmd_init_feedback)(cmdbuf, &source, &draw->feedback))
      goto oom;

   const bool views =
      info->writes_viewport && dyns->vp.viewport_count > 1 && !base->no_raster;
   const bool separate = views &&
                         !instance->drirc.misc.geometry_viewport_order &&
                         viewports_separate(&dyns->vp);

   /* Small draws share a batch. The others are done in parts. */
   bool small = known && !forced_prims && prims <= MAX_PART_PRIMS &&
                vertices <= UINT32_MAX;
   struct gs_output_size output = {0};
   struct gs_heap_layout layout = {0};

   if (!panvk_per_arch(init_pre_rast_heap)(dev, tess != NULL))
      goto oom;

   const uint64_t heap_B = pan_kmod_bo_size(
      tess ? dev->pre_rast.gs_heap->bo : dev->pre_rast.heap->bo);

   if (small) {
      const uint32_t cores = panvk_per_arch(core_count)(dev);
      const uint64_t invocations =
         vertices *
            panvk_per_arch(shader_cost)(input_shader(cmdbuf, draw)) +
         prims * main_cost(gs);

      output = max_output_size(info, prims);
      layout = get_heap_layout(cmdbuf, draw, info, vertices, prims, &output,
                               base->no_raster, layer_count);
      small = layout.size <= heap_B &&
              invocations <= (uint64_t)PANVK_PART_INVOCATIONS * cores &&
              (base->no_raster ||
               output.vertices * layer_count *
                     panvk_per_arch(shader_cost)(rast) <=
                  (uint64_t)PANVK_PASS_VERTICES * cores);

      /* There can be as many changes of the viewport as primitives */
      if (views && !separate &&
          output.indices / mesa_vertices_per_prim(info->output_prim) >
             PANLIB_GS_VIEW_SLOTS)
         small = false;
   }

   uint64_t viewports = 0;

   if (info->writes_viewport && !base->no_raster) {
      viewports = emit_viewports(cmdbuf);
      if (!viewports)
         goto oom;
   }

   if (views) {
      struct pan_ptr jobs = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, layer_count * sizeof(struct panlib_gs_view_jobs), 64);

      if (!jobs.gpu)
         goto oom;

      memset(jobs.cpu, 0, layer_count * sizeof(struct panlib_gs_view_jobs));
      base->view_jobs = jobs.cpu;
      base->view_jobs_gpu = jobs.gpu;
      base->views = mem.gpu + offsetof(struct panvk_gs_data, views);
      draw->views_cpu = &data->views;
      data->views = (struct panlib_gs_views){
         .descs_stride_B = pan_size(VIEWPORT),
         .count = dyns->vp.viewport_count,
         .separate = separate,
      };
   }

   base->max_jobs = 12;
   base->prepare_descs = prepare_gs_descs;
   base->launch = launch_gs;
   base->prim = info->output_prim;
   base->instance_count = 1;
   draw->gs_params = mem.gpu + offsetof(struct panvk_gs_data, gs);
   data->gs = (struct panlib_gs_params){
      .input_topology = topology,

      /* The order of captured vertices does not depend on the mode */
      .provoking_last = gs && dyns->rs.provoking_vertex ==
                                 VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
      .prims = draw->prims,
      .draw_prims = draw->prims,
      .viewports = viewports,
      .nr_prims = prims,
      .slots = info->slots,
      .vertex_stride_B = util_bitcount64(info->per_vertex_outputs) * 16,
      .count_words = info->count_words,
      .output_vertices = mesa_vertices_per_prim(info->output_prim),
      .split_vertices = split_vertices(info),
      .tess_params = tess ? tess->tess_params : 0,
      .flip_winding =
         tess && tess->flip_winding && topology == MESA_PRIM_TRIANGLES,
      .has_stream_sums = gs && draw->feedback.copy,
   };

   if (tess) {
      data->heap = (struct poly_heap){
         .base = dev->pre_rast.gs_heap->addr.dev,
         .size = heap_B,
      };
      draw->part_heap = mem.gpu + offsetof(struct panvk_gs_data, heap);
   } else {
      draw->part_heap = panvk_priv_mem_dev_addr(dev->pre_rast.heap_state);
   }

   if (!is_dynamic(info) && !base->no_raster) {
      if (info->output_prim == MESA_PRIM_LINES)
         base->prim = MESA_PRIM_LINE_STRIP;
      else if (info->output_prim == MESA_PRIM_TRIANGLES)
         base->prim = MESA_PRIM_TRIANGLE_STRIP;

      base->index_size = sizeof(uint8_t);

      const uint32_t count = info->static_indices ? info->static_indices
                             : small              ? 0
                                                  : info->static_vertices;

      if (count) {
         base->index_buffer = emit_static_indices(cmdbuf, info, count);
         if (!base->index_buffer)
            goto oom;
      }
   } else {
      base->index_size = sizeof(uint32_t);
   }

   if (!small) {
      struct panlib_gs_loop loop = init_loop(
         cmdbuf, draw, info, topology, restart, layer_count, forced_prims,
         tess != NULL, heap_B);

      if (!loop.max_prims)
         goto oom;

      loop.part.open_passes = views && !separate;

      if (!panvk_per_arch(cmd_alloc_part_loop)(cmdbuf, base, &loop,
                                               sizeof(loop)))
         goto oom;

      base->heap = panvk_priv_mem_dev_addr(base->loop) +
                   offsetof(struct panlib_gs_loop, part.heap);
      base->index_range = mem.gpu + offsetof(struct panvk_gs_data, index_range);
      draw->targets = mem.gpu + offsetof(struct panvk_gs_data, targets);
      draw->targets_cpu = &data->targets;

      if (!base->no_raster) {
         const uint32_t draws =
            loop.pass_layers < loop.layers ? loop.layers : 1;
         struct pan_ptr cmds = panvk_cmd_alloc_dev_mem(
            cmdbuf, desc, draws * sizeof(struct poly_indirect_draw), 64);

         if (!cmds.gpu)
            goto oom;

         base->draw_cmd = cmds.gpu;
         base->draw_cmd_stride =
            draws > 1 ? sizeof(struct poly_indirect_draw) : 0;
      }

      /* The setup kernel sets what depends on the draw command */
      if (!tess)
         panvk_per_arch(cmd_fill_sw_vs_params)(cmdbuf, api, 0, &data->vs);
      return true;
   }

   base->heap_B = layout.size;
   if (!base->no_raster)
      base->tiler_B = output.indices * 8 / 3 * layer_count;

   const uint64_t heap = panvk_per_arch(cmd_alloc_pre_rast_heap)(cmdbuf, base);
   if (!heap)
      goto oom;

   data->gs.vertex_out = heap + layout.vertex_out;
   data->gs.words = heap + layout.words;
   data->gs.counts = heap + layout.counts;
   data->gs.sums = heap + layout.sums;
   data->gs.map = heap + layout.map;
   data->gs.stream_sums =
      data->gs.has_stream_sums ? heap + layout.stream_sums : 0;
   panvk_per_arch(cmd_fill_sw_vs_params)(cmdbuf, api, heap + layout.vs_out,
                                         &data->vs);

   if (base->no_raster) {
      /* No draw follows the shaders */
   } else if (is_dynamic(info)) {
      /* Each layer has two jobs at most */
      struct pan_ptr jobs = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, 2 * layer_count * sizeof(struct panlib_gs_job), 64);

      if (!jobs.gpu)
         goto oom;

      base->jobs = jobs.cpu;
      base->nr_jobs = (rast->info.vs.idvs ? 1 : 2) * layer_count;
      draw->jobs = jobs.gpu;
      base->index_buffer = heap + layout.indices;
      base->varyings = heap + layout.varyings;
      base->vertex_count = output.vertices;
      base->index_count = output.indices;
   } else {
      base->vertex_count = info->static_vertices;
      base->instance_count = prims;
      base->index_count = info->static_indices;
   }

   return true;

oom:
   panvk_pool_free_mem(&base->loop);
   vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return false;
}
