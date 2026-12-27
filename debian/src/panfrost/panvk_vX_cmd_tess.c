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
#include "panvk_cmd_precomp.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_device.h"
#include "panvk_meta.h"
#include "panvk_shader.h"

#include "pan_encoder.h"
#include "draw_helper.h"
#include "pan_jc.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "tessellation.h"
#include "util/os_misc.h"
#ifdef HAVE_PIE_GPU
#include "pie_drm.h"
#endif

static_assert(offsetof(struct panvk_sw_vs_params, first_vertex) ==
                 offsetof(struct panlib_sw_vs_params, first_vertex),
              "panlib_sw_vs_params is the start of panvk_sw_vs_params");
static_assert(offsetof(struct panvk_sw_vs_params, first_instance) ==
                 offsetof(struct panlib_sw_vs_params, first_instance),
              "panlib_sw_vs_params is the start of panvk_sw_vs_params");

/* A job chain has 500 ms. The limits below aim at a fifth of that. They are for
 * one shader core and for shaders of up to SMALL_SHADER_CYCLES.
 */
#define PASS_VERTICES       150000
#define PART_INVOCATIONS    300000
#define SMALL_SHADER_CYCLES 64

/* Size of the heap, and largest size of the memory for a pass */
#define HEAP_B     (4 << 20)
#define MAX_PASS_B (128 << 20)

/* Room for the alignment of the allocations of a draw */
#define DRAW_EXTRA_B 256

/* Tiler heap memory for one primitive, and for any draw */
#define TILER_PRIM_B 8
#define TILER_DRAW_B (1 << 20)

/* Memory of one draw that the GPU writes to */
struct panvk_tess_data {
   struct poly_tess_params tess;
   struct panvk_sw_vs_params vs;
   struct poly_indirect_draw draw;
   uint32_t _pad;
   struct libpan_draw_helper_index_min_max_result index_range;
   struct panlib_tess_targets targets;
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

static uint64_t
alloc_varying(struct panvk_cmd_buffer *cmdbuf, uint64_t size)
{
   if (size > UINT32_MAX)
      return 0;

   return panvk_cmd_alloc_dev_mem(cmdbuf, varying, MAX2(size, 16), 64).gpu;
}

/* What the indirect draw helper allocates for the varyings of a draw */
static void
varying_size(const struct panvk_cmd_buffer *cmdbuf, uint32_t *stride_B,
             uint32_t *extra_B)
{
   *stride_B = 0;

   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++)
      *stride_B += cmdbuf->state.gfx.link.buf_strides[i];

   *extra_B = PANVK_VARY_BUF_MAX * 64;
}

uint64_t
panvk_per_arch(tess_max_pass_size)(void)
{
   uint64_t size = MAX_PASS_B, ram;

   if (os_get_total_physical_memory(&ram))
      size = MIN2(size, ram / 16);

#ifdef HAVE_PIE_GPU
   const struct gpud_gpu_memory_limits limits = pie_drm_memory_limits();

   size = MIN3(size, limits.session_bytes / 3, limits.allocation_bytes);
#endif

   static_assert(65 * 65 * (sizeof(struct poly_tess_point) +
                            PAN_MAX_VARYINGS * 16 + 16 + 2) +
                    64 * 64 * 6 * 4 + PANVK_VARY_BUF_MAX * 64 + DRAW_EXTRA_B <
                 HEAP_B, "one patch must fit");
   return size >= HEAP_B ? ROUND_DOWN_TO(size, 2 << 20) : 0;
}

void
panvk_per_arch(device_init_tess)(struct panvk_device *dev)
{
   dev->tess.max_pass_B = panvk_per_arch(tess_max_pass_size)();
   simple_mtx_init(&dev->tess.lock, mtx_plain);
}

void
panvk_per_arch(device_cleanup_tess)(struct panvk_device *dev)
{
   panvk_pool_free_mem(&dev->tess.commit_jobs);
   panvk_pool_free_mem(&dev->tess.heap_state);
   panvk_priv_bo_unref(dev->tess.pass);
   panvk_priv_bo_unref(dev->tess.heap);
   simple_mtx_destroy(&dev->tess.lock);
}

/* Create the heap with the first tessellated draw */
static bool
init_heap(struct panvk_device *dev)
{
   simple_mtx_lock(&dev->tess.lock);

   if (!dev->tess.heap) {
      struct panvk_priv_bo *bo = NULL;

      dev->tess.heap_state =
         panvk_pool_alloc_mem(&dev->mempools.rw,
                              (struct panvk_pool_alloc_info){
                                 .size = sizeof(struct poly_heap),
                                 .alignment = 64,
                              });

      if (panvk_priv_mem_check_alloc(dev->tess.heap_state)) {
         for (unsigned size = HEAP_B; size >= (64 << 10); size /= 2) {
            if (panvk_priv_bo_create(dev, size, PAN_KMOD_BO_FLAG_NO_MMAP,
                                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
                                     &bo) == VK_SUCCESS)
               break;
         }
      }

      if (bo) {
         panvk_priv_mem_write(dev->tess.heap_state, 0, struct poly_heap, state) {
            state->base = bo->addr.dev;
            state->bottom = 0;
            state->size = pan_kmod_bo_size(bo->bo);
         }
         dev->tess.heap = bo;
      } else {
         panvk_pool_free_mem(&dev->tess.heap_state);
      }
   }

   const bool ok = dev->tess.heap != NULL;

   simple_mtx_unlock(&dev->tess.lock);
   return ok;
}

/* Tiler heap memory for primitives with this many indices in all */
uint64_t
panvk_per_arch(tess_tiler_size)(uint32_t indices)
{
   return TILER_DRAW_B + (uint64_t)indices * TILER_PRIM_B / 3;
}

/* Cost of a shader invocation, 1 for a small shader */
static uint32_t
shader_cost(const struct panvk_shader_variant *shader)
{
   const struct bifrost_stats *stats = &shader->info.stats.bifrost;
   float cycles = stats->cycles;

   if (shader->info.stage == MESA_SHADER_VERTEX && shader->info.vs.idvs)
      cycles += shader->info.stats_idvs_varying.bifrost.cycles;

   /* The length of loops is not known */
   if (stats->loops)
      cycles *= 8;

   return DIV_ROUND_UP((uint32_t)ceilf(cycles) + 1, SMALL_SHADER_CYCLES);
}

static uint32_t
core_count(const struct panvk_device *dev)
{
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   return MAX2(util_bitcount64(phys_dev->kmod.dev->props.shader_present), 1);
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

bool
panvk_per_arch(cmd_init_tess_draw)(struct panvk_cmd_buffer *cmdbuf,
                                   struct panvk_tess_draw *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   const struct panvk_tess_info *vs = &cmdbuf->state.gfx.vs.shader->tess;
   const struct panvk_tess_info *tcs = &cmdbuf->state.gfx.tcs.shader->tess;
   const struct panvk_tess_info modes = tess_modes(cmdbuf), *tes = &modes;
   const uint32_t patch_size = dyns->ts.patch_control_points;
   const uint64_t patches =
      (uint64_t)(draw->vertex_count / patch_size) * draw->instance_count;

   if (!patches && !draw->indirect_cmd)
      return false;

   uint32_t varying_stride_B, varying_extra_B;
   uint32_t patch_vertices, patch_indices;

   varying_size(cmdbuf, &varying_stride_B, &varying_extra_B);
   max_patch_size(tes, &patch_vertices, &patch_indices);

   /* The largest draw of one patch, and what the shaders before the tessellator
    * need for a patch
    */
   const uint64_t patch_B =
      patch_indices * 4 +
      patch_vertices * (sizeof(struct poly_tess_point) +
                        (uint64_t)varying_stride_B);
   const uint32_t patch_setup_B =
      patch_size * util_bitcount64(vs->per_vertex_outputs) * 16 +
      tcs->tcs_stride_B + 2 * sizeof(uint32_t);

   const uint32_t cores = core_count(dev);
   const uint32_t max_vertices =
      MAX2(PASS_VERTICES * cores / shader_cost(get_hw_vs(cmdbuf)), 1);
   const uint32_t setup_cost =
      patch_size * shader_cost(get_vs_variant(cmdbuf)) +
      tcs->tcs_vertices_out *
         shader_cost(panvk_shader_only_variant(cmdbuf->state.gfx.tcs.shader));

   if (!init_heap(dev)) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const uint64_t heap_B = pan_kmod_bo_size(dev->tess.heap->bo);
   const bool small =
      !draw->indirect_cmd &&
      patches <= (heap_B - DRAW_EXTRA_B - varying_extra_B) / patch_B &&
      patches * patch_vertices <= max_vertices &&
      patches * setup_cost <= PART_INVOCATIONS * cores;

   struct panlib_tess_loop loop = {0};
   uint64_t vs_out = 0, tcs_out = 0, counts = 0;

   if (small) {
      draw->patches = draw->vertex_count / patch_size;
      draw->vertex_count = draw->patches * patch_size;
      draw->heap_B = patches * patch_B + DRAW_EXTRA_B + varying_extra_B;
      draw->tiler_B = panvk_per_arch(tess_tiler_size)(patches * patch_indices);

      counts = alloc_varying(cmdbuf, patches * 2 * sizeof(uint32_t));
      tcs_out = alloc_varying(cmdbuf, patches * tcs->tcs_stride_B);
      vs_out = alloc_varying(cmdbuf,
                             patches * patch_size *
                                util_bitcount64(vs->per_vertex_outputs) * 16);
      if (!counts || !tcs_out || !vs_out)
         goto oom;
   } else {
      const uint64_t max_patches = MAX2(
         MIN3((heap_B - DRAW_EXTRA_B) / patch_setup_B,
              PART_INVOCATIONS * cores / setup_cost,
              BITFIELD_BIT(2 * POLY_TESS_PATCH_ID_BITS)),
         1);

      loop = (struct panlib_tess_loop){
         .max_patches = draw->indirect_cmd ? max_patches
                                           : MIN2(max_patches, patches),
         .max_vertices = MAX2(max_vertices, patch_vertices),
         .varying_stride_B = varying_stride_B,
         .varying_extra_B = varying_extra_B,
         .max_heap_B = dev->tess.max_pass_B - DRAW_EXTRA_B,
      };

      draw->loop = panvk_pool_alloc_mem(&dev->mempools.rw,
                                        (struct panvk_pool_alloc_info){
                                           .size = sizeof(loop),
                                           .alignment = 64,
                                        });
      if (!panvk_priv_mem_check_alloc(draw->loop))
         goto oom;

      panvk_priv_mem_write_array(draw->loop, 0, struct panlib_tess_loop, 1, ptr)
         *ptr = loop;

      /* The setup kernel reads the size of the draw from memory */
      if (!draw->indirect_cmd) {
         uint32_t cmd[5], n = 0;

         cmd[n++] = draw->vertex_count;
         cmd[n++] = draw->instance_count;
         if (draw->index_size)
            cmd[n++] = draw->first_index;
         cmd[n++] = draw->first_vertex;
         cmd[n++] = draw->first_instance;

         struct pan_ptr ptr =
            panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(cmd), 16);

         if (!ptr.gpu)
            goto oom;

         memcpy(ptr.cpu, cmd, n * sizeof(cmd[0]));
         draw->indirect_cmd = ptr.gpu;
      }

      /* The setup kernel sets the size of the jobs */
      draw->patches = 1;
      draw->vertex_count = patch_size;
      draw->instance_count = 1;
      draw->first_index = 0;
   }

   struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panvk_tess_data), 64);
   if (!mem.gpu)
      goto oom;

   struct panvk_tess_data *data = mem.cpu;
   const uint32_t wg_size[3] = {PANVK_SW_VS_LOCAL_SIZE, 1, 1};

   memset(data, 0, sizeof(*data));
   draw->tess_params = mem.gpu + offsetof(struct panvk_tess_data, tess);
   draw->vertex_params = mem.gpu + offsetof(struct panvk_tess_data, vs);
   draw->draw_cmd = mem.gpu + offsetof(struct panvk_tess_data, draw);
   draw->index_range = mem.gpu + offsetof(struct panvk_tess_data, index_range);
   draw->targets_cpu = &data->targets;
   draw->targets = mem.gpu + offsetof(struct panvk_tess_data, targets);

   draw->heap = panvk_priv_mem_check_alloc(draw->loop)
                   ? panvk_priv_mem_dev_addr(draw->loop) +
                        offsetof(struct panlib_tess_loop, heap)
                   : panvk_priv_mem_dev_addr(dev->tess.heap_state);

   data->tess = (struct poly_tess_params){
      .heap = panvk_priv_mem_dev_addr(dev->tess.heap_state),
      .out_draws = draw->draw_cmd,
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

   poly_vertex_params_init(&data->vs.poly, vs->per_vertex_outputs, wg_size);
   poly_vertex_params_set_draw(&data->vs.poly, draw->vertex_count,
                               draw->instance_count);
   data->vs.poly.output_buffer = vs_out;

   if (draw->index_size) {
      uint32_t range_el = cmdbuf->state.gfx.ib.size / draw->index_size;

      data->vs.poly.index_buffer = cmdbuf->state.gfx.ib.dev_addr +
                                   (uint64_t)draw->first_index * draw->index_size;
      data->vs.poly.index_size_B = draw->index_size;
      data->vs.poly.index_buffer_range_el =
         poly_index_buffer_range_el(range_el, draw->first_index);
   }

   for (unsigned i = 0; i < MAX_VS_ATTRIBS; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         const struct vk_vertex_binding_state *binding =
            &vi->bindings[vi->attributes[i].binding];

         if (binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
            data->vs.instance_mask |= BITFIELD_BIT(i);
            data->vs.steps[i] = binding->divisor;
         }
      }
   }

   draw->prim = tes->points                             ? MESA_PRIM_POINTS
                : tes->mode == TESS_PRIMITIVE_ISOLINES  ? MESA_PRIM_LINES
                                                        : MESA_PRIM_TRIANGLES;
   draw->flip_front_face =
      tes->ccw ^
      (dyns->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);

   return true;

oom:
   panvk_pool_free_mem(&draw->loop);
   vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return false;
}

static VkResult
prepare_stage_descs(struct panvk_cmd_buffer *cmdbuf,
                    const struct panvk_shader_desc_info *info,
                    struct panvk_shader_desc_state *state, struct pan_ptr *job)
{
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;

   VkResult result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
      cmdbuf, desc_state, info, true, state);
   if (result != VK_SUCCESS)
      return result;

   result =
      panvk_per_arch(cmd_prepare_dyn_ssbos)(cmdbuf, desc_state, info, state);
   if (result != VK_SUCCESS)
      return result;

   return panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, info, &cmdbuf->state.gfx.desc_state, state, 0, job);
}

static unsigned
add_copy_desc_job(struct panvk_batch *batch, const struct pan_ptr *job)
{
   if (!job->gpu)
      return 0;

   util_dynarray_append(&batch->jobs, job->cpu);
   return pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0,
                         0, job, false);
}

VkResult
panvk_per_arch(cmd_prepare_tess_descs)(struct panvk_cmd_buffer *cmdbuf,
                                       struct panvk_tess_draw *draw)
{
   VkResult result = VK_SUCCESS;

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, TCS))
      result = prepare_stage_descs(
         cmdbuf, &cmdbuf->state.gfx.tcs.shader->desc_info,
         &cmdbuf->state.gfx.tcs.desc, &draw->tcs_copy_desc);

   if (result == VK_SUCCESS &&
       (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, TES)))
      result = prepare_stage_descs(
         cmdbuf, &cmdbuf->state.gfx.tes.shader->desc_info,
         &cmdbuf->state.gfx.tes.desc, &draw->tes_copy_desc);

   return result;
}

#define JOB_ERROR UINT_MAX

static unsigned
dispatch_stage(struct panvk_cmd_buffer *cmdbuf,
               const struct panvk_tess_draw *draw,
               const struct panvk_shader_variant *shader,
               const struct panvk_shader_desc_state *desc,
               uint64_t attributes, uint64_t attribute_bufs, uint32_t count_x,
               uint32_t count_y, unsigned dep1, unsigned dep2,
               uint64_t *job_addr, uint64_t *push_uniforms_addr)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr push_uniforms;

   /* An empty shader has no binary. Keep the first dependency. */
   if (!shader->bin_size)
      return dep1;

   VkResult result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, shader, &push_uniforms, 1);
   if (result != VK_SUCCESS)
      return JOB_ERROR;

   struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!job.gpu)
      return JOB_ERROR;

   util_dynarray_append(&batch->jobs, job.cpu);

   pan_pack_work_groups_compute(
      pan_section_ptr(job.cpu, COMPUTE_JOB, INVOCATION), count_x, count_y, 1,
      shader->cs.local_size.x, 1, 1, false, false);

   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = util_logbase2_ceil(shader->cs.local_size.x + 1) + 2;
   }

   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(shader->rsd);
      cfg.attributes = attributes;
      cfg.attribute_buffers = attribute_bufs;
      cfg.thread_storage = batch->tls.gpu;
      cfg.uniform_buffers = desc->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = push_uniforms.gpu;
      cfg.textures = desc->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = desc->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }

   *job_addr = job.gpu;
   *push_uniforms_addr = push_uniforms.gpu;

   batch->tlsinfo.tls.size =
      MAX2(batch->tlsinfo.tls.size, shader->info.tls_size);

   return pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false,
                         draw->indirect_cmd != 0, dep1, dep2, &job, false);
}

/* A job must not be prefetched before the setup kernel has patched it */
static enum panlib_barrier
tess_barrier(const struct panvk_tess_draw *draw)
{
   return draw->indirect_cmd ? PANLIB_BARRIER_JM_SUPPRESS_PREFETCH
                             : PANLIB_BARRIER_NONE;
}

static unsigned
tessellate(struct panvk_cmd_buffer *cmdbuf, const struct panvk_tess_draw *draw,
           enum poly_tess_mode mode, unsigned dep1, unsigned dep2,
           uint64_t *job_addr)
{
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const uint32_t patches = draw->patches * draw->instance_count;
   const uint64_t loop = panvk_priv_mem_check_alloc(draw->loop)
                            ? panvk_priv_mem_dev_addr(draw->loop)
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

/* All jobs before the draw. For a draw that is done in parts, the jobs up to the
 * plan go to a batch of their own, which is put before the current one.
 */
unsigned
panvk_per_arch(cmd_launch_tess)(struct panvk_cmd_buffer *cmdbuf,
                                const struct panvk_tess_draw *draw,
                                uint64_t vs_attribs, uint64_t vs_attrib_bufs,
                                const struct pan_ptr *vs_copy_desc,
                                const struct pan_ptr *fs_copy_desc)
{
   const struct panvk_shader_desc_state *tcs_desc = &cmdbuf->state.gfx.tcs.desc;
   struct panvk_batch *draw_batch = cmdbuf->cur_batch;
   const bool parts = panvk_priv_mem_check_alloc(draw->loop);
   const uint64_t loop = parts ? panvk_priv_mem_dev_addr(draw->loop) : 0;

   cmdbuf->state.gfx.sysvals.poly.vertex_params = draw->vertex_params;
   cmdbuf->state.gfx.sysvals.poly.tess_params = draw->tess_params;

   if (parts) {
      cmdbuf->cur_batch = NULL;

      struct panvk_batch *batch = panvk_per_arch(cmd_open_batch)(cmdbuf);

      panvk_priv_bo_ref(panvk_priv_mem_bo(draw->loop));
      batch->tess.loop = draw->loop;

      if (panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true) != VK_SUCCESS) {
         panvk_per_arch(cmd_close_batch)(cmdbuf);
         cmdbuf->cur_batch = draw_batch;
         return 0;
      }
   }

   const struct panvk_shader_variant *vs = get_vs_variant(cmdbuf);
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint64_t vs_job = 0, tcs_job = 0, count_job = 0, emit_job, vs_push = 0,
            unused;
   unsigned vs_copy_job = add_copy_desc_job(cmdbuf->cur_batch, vs_copy_desc);
   unsigned tcs_copy_job =
      add_copy_desc_job(cmdbuf->cur_batch, &draw->tcs_copy_desc);
   unsigned tes_copy_job =
      add_copy_desc_job(cmdbuf->cur_batch, &draw->tes_copy_desc);
   add_copy_desc_job(cmdbuf->cur_batch, fs_copy_desc);

   if (parts) {
      const uint32_t index_size = draw->index_size;

      panlib_tess_setup(
         &ctx, panlib_1d_with_jm_deps(1, vs_copy_job, 0),
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->indirect_cmd,
         draw->tess_params, draw->vertex_params, cmdbuf->state.gfx.ib.dev_addr,
         index_size ? cmdbuf->state.gfx.ib.size / index_size : 0, index_size,
         loop, draw->targets);
      vs_copy_job = cmdbuf->cur_batch->vtc_jc.job_index;
   }

   unsigned job = dispatch_stage(
      cmdbuf, draw, vs, &cmdbuf->state.gfx.vs.desc, vs_attribs,
      vs_attrib_bufs, DIV_ROUND_UP(draw->vertex_count, PANVK_SW_VS_LOCAL_SIZE),
      draw->instance_count, vs_copy_job, 0, &vs_job, &vs_push);

   if (job != JOB_ERROR)
      job = dispatch_stage(
         cmdbuf, draw, panvk_shader_only_variant(cmdbuf->state.gfx.tcs.shader),
         tcs_desc, tcs_desc->img_attrib_table,
         tcs_desc->tables[PANVK_BIFROST_DESC_TABLE_IMG], draw->patches,
         draw->instance_count, job, tcs_copy_job, &tcs_job, &unused);

   if (job != JOB_ERROR)
      job = tessellate(cmdbuf, draw, POLY_TESS_MODE_COUNT, job, 0, &count_job);

   if (parts) {
      if (job != JOB_ERROR)
         panlib_tess_plan(&ctx, panlib_1d_with_jm_deps(1, job, 0),
                          PANLIB_BARRIER_NONE, draw->tess_params, loop);

      panvk_per_arch(cmd_close_batch)(cmdbuf);
      cmdbuf->cur_batch = draw_batch;
   }

   if (job == JOB_ERROR)
      return 0;

   if (parts) {
      panlib_tess_pass(&ctx, panlib_1d(1),
                       PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, draw->tess_params,
                       loop, draw->index_range, draw->targets);
   } else {
      if (!draw_batch->tess.reset_job) {
         struct pan_ptr write_job =
            panvk_cmd_alloc_desc(cmdbuf, WRITE_VALUE_JOB);
         if (!write_job.gpu)
            return 0;

         pan_section_pack(write_job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
            payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_32;
            payload.address = draw->heap + offsetof(struct poly_heap, bottom);
         }
         util_dynarray_append(&draw_batch->jobs, write_job.cpu);
         draw_batch->tess.reset_job =
            pan_jc_add_job(&draw_batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE,
                           false, false, 0, 0, &write_job, false);
      }

      draw_batch->tess.heap_B += draw->heap_B;
      draw_batch->tess.tiler_B += draw->tiler_B;
      panlib_prefix_sum_tess(
         &ctx, panlib_1d_with_jm_deps(1, job, draw_batch->tess.reset_job),
         PANLIB_BARRIER_NONE, draw->tess_params, draw->index_range);
   }

   job = tessellate(cmdbuf, draw, POLY_TESS_MODE_WITH_COUNTS,
                    draw_batch->vtc_jc.job_index, parts ? 0 : tes_copy_job,
                    &emit_job);

   if (parts) {
      *draw->targets_cpu = (struct panlib_tess_targets){
         .vs_job = vs_job,
         .tcs_job = tcs_job,
         .count_job = count_job,
         .emit_job = emit_job,
      };

      if (vs_push && shader_uses_sysval(vs, graphics, vs.first_vertex))
         draw->targets_cpu->first_vertex =
            vs_push + shader_remapped_sysval_offset(
                         vs, sysval_offset(graphics, vs.first_vertex));

      if (vs_push && shader_uses_sysval(vs, graphics, vs.base_instance))
         draw->targets_cpu->base_instance =
            vs_push + shader_remapped_sysval_offset(
                         vs, sysval_offset(graphics, vs.base_instance));
   }

   return job;
}
