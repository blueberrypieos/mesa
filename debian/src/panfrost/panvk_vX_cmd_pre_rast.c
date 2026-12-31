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
#include "panvk_cmd_push_constant.h"
#include "panvk_device.h"
#include "panvk_meta.h"
#include "panvk_shader.h"

#include "pan_encoder.h"
#include "pan_jc.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "jm_geometry.h"
#include "pre_rast.h"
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

/* Largest size of the memory for a pass */
#define MAX_PASS_B (128 << 20)

/* Vertices that a part of a list with adjacency reads, in one thread. An indexed
 * strip takes 18 us for each of them.
 */
#define PANVK_ADJACENCY_PART_VERTICES (8 << 10)

/* Tiler heap memory for one primitive, and for any draw */
#define TILER_PRIM_B 8
#define TILER_DRAW_B (1 << 20)

uint64_t
panvk_per_arch(cmd_alloc_pre_rast_output)(struct panvk_cmd_buffer *cmdbuf,
                                          uint64_t size)
{
   if (size > UINT32_MAX)
      return 0;

   return panvk_cmd_alloc_dev_mem(cmdbuf, varying, MAX2(size, 16), 64).gpu;
}

void
panvk_per_arch(cmd_pre_rast_varying_size)(
   const struct panvk_cmd_buffer *cmdbuf, uint32_t layer_count,
   uint32_t *stride_B, uint32_t *extra_B)
{
   *stride_B = 0;

   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++)
      *stride_B += cmdbuf->state.gfx.link.buf_strides[i] * layer_count;

   *extra_B = PANVK_VARY_BUF_MAX * 64 * layer_count;
}

/* Zero if there is too little memory for one patch */
uint64_t
panvk_per_arch(pre_rast_max_pass_size)(void)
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
                    64 * 64 * 6 * 4 + PANVK_VARY_BUF_MAX * 64 +
                    PANVK_PRE_RAST_EXTRA_B <
                 PANVK_PRE_RAST_HEAP_B, "one patch must fit");
   return size >= PANVK_PRE_RAST_HEAP_B ? ROUND_DOWN_TO(size, 2 << 20) : 0;
}

void
panvk_per_arch(device_init_pre_rast)(struct panvk_device *dev)
{
   dev->pre_rast.max_pass_B = panvk_per_arch(pre_rast_max_pass_size)();
   simple_mtx_init(&dev->pre_rast.lock, mtx_plain);
}

void
panvk_per_arch(device_cleanup_pre_rast)(struct panvk_device *dev)
{
   panvk_pool_free_mem(&dev->pre_rast.commit_jobs);
   panvk_pool_free_mem(&dev->pre_rast.heap_state);
   panvk_priv_bo_unref(dev->pre_rast.pass);
   panvk_priv_bo_unref(dev->pre_rast.tess_pass);
   panvk_priv_bo_unref(dev->pre_rast.gs_heap);
   panvk_priv_bo_unref(dev->pre_rast.heap);
   simple_mtx_destroy(&dev->pre_rast.lock);
}

/* Takes a smaller heap if there is no memory for the full size */
static struct panvk_priv_bo *
create_heap(struct panvk_device *dev)
{
   for (unsigned size = PANVK_PRE_RAST_HEAP_B; size >= (64 << 10); size /= 2) {
      struct panvk_priv_bo *bo;

      if (panvk_priv_bo_create(dev, size, PAN_KMOD_BO_FLAG_NO_MMAP,
                               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
                               &bo) == VK_SUCCESS)
         return bo;
   }

   return NULL;
}

bool
panvk_per_arch(init_pre_rast_heap)(struct panvk_device *dev, bool tess_gs)
{
   simple_mtx_lock(&dev->pre_rast.lock);

   if (!dev->pre_rast.heap) {
      dev->pre_rast.heap_state =
         panvk_pool_alloc_mem(&dev->mempools.rw,
                              (struct panvk_pool_alloc_info){
                                 .size = sizeof(struct poly_heap),
                                 .alignment = 64,
                              });

      struct panvk_priv_bo *bo =
         panvk_priv_mem_check_alloc(dev->pre_rast.heap_state) ? create_heap(dev)
                                                              : NULL;

      if (bo) {
         panvk_priv_mem_write(dev->pre_rast.heap_state, 0, struct poly_heap,
                              state) {
            state->base = bo->addr.dev;
            state->bottom = 0;
            state->size = pan_kmod_bo_size(bo->bo);
         }
         dev->pre_rast.heap = bo;
      } else {
         panvk_pool_free_mem(&dev->pre_rast.heap_state);
      }
   }

   if (tess_gs && !dev->pre_rast.gs_heap)
      dev->pre_rast.gs_heap = create_heap(dev);

   const bool ok =
      dev->pre_rast.heap && (!tess_gs || dev->pre_rast.gs_heap);

   simple_mtx_unlock(&dev->pre_rast.lock);
   return ok;
}

uint32_t
panvk_per_arch(pre_rast_job_count)(const struct panvk_pre_rast_draw *draw,
                                   uint32_t layer_count)
{
   const uint32_t layer_jobs = draw->views ? 4 + PANLIB_GS_VIEW_SLOTS : 4;

   return draw->max_jobs + (layer_jobs * layer_count);
}

uint64_t
panvk_per_arch(cmd_alloc_pre_rast_heap)(struct panvk_cmd_buffer *cmdbuf,
                                        const struct panvk_pre_rast_draw *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const uint64_t size = ALIGN_POT(draw->heap_B, 64);
   const uint32_t jobs = panvk_per_arch(pre_rast_job_count)(
      draw, cmdbuf->state.gfx.render.layer_count);
   const uint64_t heap_B = pan_kmod_bo_size(dev->pre_rast.heap->bo);
   struct panvk_batch *batch = cmdbuf->cur_batch;

   assert(size <= heap_B);

   if (batch->pre_rast.heap_B + size > heap_B ||
       batch->vtc_jc.job_index + jobs >= UINT16_MAX) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      if (!batch)
         return 0;
   }

   const uint64_t addr = dev->pre_rast.heap->addr.dev + batch->pre_rast.heap_B;

   batch->pre_rast.heap_B += size;
   if (draw->tiler_B)
      batch->pre_rast.tiler_B =
         MAX2(batch->pre_rast.tiler_B + draw->tiler_B, TILER_DRAW_B);

   return addr;
}

/* Tiler heap memory for primitives with this many indices in all */
uint64_t
panvk_per_arch(pre_rast_tiler_size)(uint32_t indices, uint32_t layer_count)
{
   return TILER_DRAW_B +
          (uint64_t)indices * TILER_PRIM_B / 3 * MAX2(layer_count, 1);
}

uint32_t
panvk_per_arch(shader_cost)(const struct panvk_shader_variant *shader)
{
   const struct bifrost_stats *stats = &shader->info.stats.bifrost;
   float cycles = stats->cycles;

   if (shader->info.stage == MESA_SHADER_VERTEX && shader->info.vs.idvs)
      cycles += shader->info.stats_idvs_varying.bifrost.cycles;

   /* The length of loops is not known */
   if (stats->loops)
      cycles *= 8;

   return DIV_ROUND_UP((uint32_t)ceilf(cycles) + 1, PANVK_SMALL_SHADER_CYCLES);
}

uint32_t
panvk_per_arch(core_count)(const struct panvk_device *dev)
{
   const struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   return MAX2(util_bitcount64(phys_dev->kmod.dev->props.shader_present), 1);
}

void
panvk_per_arch(cmd_fill_sw_vs_params)(const struct panvk_cmd_buffer *cmdbuf,
                                      const struct panvk_api_draw *api,
                                      uint64_t output_buffer,
                                      struct panvk_sw_vs_params *params)
{
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;
   const uint32_t wg_size[3] = {PANVK_SW_VS_LOCAL_SIZE, 1, 1};

   poly_vertex_params_init(&params->poly,
                           cmdbuf->state.gfx.vs.shader->tess.per_vertex_outputs,
                           wg_size);
   poly_vertex_params_set_draw(&params->poly, api->vertex_count,
                               api->instance_count);
   params->poly.output_buffer = output_buffer;

   if (api->index_size) {
      uint32_t range_el = cmdbuf->state.gfx.ib.size / api->index_size;

      /* The first element is read for an index outside of the buffer */
      params->poly.index_buffer = cmdbuf->state.gfx.ib.dev_addr;
      if (api->first_index < range_el)
         params->poly.index_buffer +=
            (uint64_t)api->first_index * api->index_size;
      params->poly.index_size_B = api->index_size;
      params->poly.index_buffer_range_el =
         poly_index_buffer_range_el(range_el, api->first_index);
   }

   for (unsigned i = 0; i < MAX_VS_ATTRIBS; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         const struct vk_vertex_binding_state *binding =
            &vi->bindings[vi->attributes[i].binding];

         if (binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
            params->instance_mask |= BITFIELD_BIT(i);
            params->steps[i] = binding->divisor;
         }
      }
   }
}

/* The command of a direct draw in GPU memory. Returns zero on failure. */
static uint64_t
upload_draw_cmd(struct panvk_cmd_buffer *cmdbuf,
                const struct panvk_api_draw *api)
{
   uint32_t cmd[5], n = 0;

   cmd[n++] = api->vertex_count;
   cmd[n++] = api->instance_count;
   if (api->index_size)
      cmd[n++] = api->first_index;
   cmd[n++] = api->first_vertex;
   cmd[n++] = api->first_instance;

   struct pan_ptr ptr = panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(cmd), 16);

   if (ptr.gpu)
      memcpy(ptr.cpu, cmd, n * sizeof(cmd[0]));

   return ptr.gpu;
}

bool
panvk_per_arch(cmd_unroll_adjacency)(struct panvk_cmd_buffer *cmdbuf,
                                     const struct panvk_api_draw *api,
                                     struct panvk_adjacency_list *list)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const uint32_t index_size = api->index_size;
   uint64_t cmd = api->indirect_cmd;
   struct panvk_priv_mem loop = {0};
   uint64_t loop_addr = 0;

   /* One run is enough, and the queue does not have to wait for it */
   const bool small =
      !cmd && api->vertex_count <= PANVK_ADJACENCY_PART_VERTICES;
   bool ok = false;

   list->parts = cmd != 0;

   if (cmd) {
      if (!panvk_per_arch(init_pre_rast_heap)(dev, false))
         goto out;

      /* The size is not known. The list has a limit, because each draw needs
       * memory for the varyings of all vertices.
       */
      const struct panvk_pre_rast_draw heap_draw = {
         .heap_B = pan_kmod_bo_size(dev->pre_rast.heap->bo),
      };

      list->index_buffer_B =
         MIN2(heap_draw.heap_B, PANVK_PASS_VERTICES * sizeof(uint32_t));
      list->index_buffer =
         panvk_per_arch(cmd_alloc_pre_rast_heap)(cmdbuf, &heap_draw);
   } else {
      /* A line strip has the most, 2 indices for each vertex */
      cmd = upload_draw_cmd(cmdbuf, api);
      list->index_buffer_B =
         (uint64_t)api->vertex_count * 2 * sizeof(uint32_t);
      list->index_buffer = panvk_per_arch(cmd_alloc_pre_rast_output)(
         cmdbuf, list->index_buffer_B);
   }

   list->draw_cmd =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc,
                              sizeof(VkDrawIndexedIndirectCommand), 16)
         .gpu;

   const struct panlib_adjacency_loop init = {
      .part.max_heap_B = UINT32_MAX,
      .max_vertices = PANVK_ADJACENCY_PART_VERTICES,
      .draws = list->parts,
   };

   if (small) {
      struct pan_ptr ptr =
         panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(init), 64);

      loop_addr = ptr.gpu;
      if (loop_addr)
         memcpy(ptr.cpu, &init, sizeof(init));
   } else {
      loop = panvk_pool_alloc_mem(&dev->mempools.rw,
                                  (struct panvk_pool_alloc_info){
                                     .size = sizeof(init),
                                     .alignment = 64,
                                  });
      if (panvk_priv_mem_check_alloc(loop)) {
         loop_addr = panvk_priv_mem_dev_addr(loop);
         panvk_priv_mem_write(loop, 0, struct panlib_adjacency_loop, state)
            *state = init;
      }
   }

   if (!cmd || !list->index_buffer || !list->draw_cmd || !loop_addr)
      goto out;

   struct panvk_batch *draw_batch = cmdbuf->cur_batch;

   if (small ? !panvk_per_arch(cmd_begin_pass_batch)(cmdbuf)
             : !panvk_per_arch(cmd_begin_part_batch)(cmdbuf, loop, list->parts))
      goto out;

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   panlib_unroll_adjacency(
      &ctx, panlib_1d(1), PANLIB_BARRIER_NONE, cmd, list->draw_cmd,
      list->index_buffer, list->index_buffer_B / sizeof(uint32_t),
      cmdbuf->state.gfx.ib.dev_addr,
      index_size ? cmdbuf->state.gfx.ib.size / index_size : 0, index_size,
      panvk_get_client_prim(cmdbuf),
      index_size && dyns->ia.primitive_restart_enable,
      dyns->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
      loop_addr);
   panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);
   ok = true;

out:
   panvk_pool_free_mem(&loop);
   if (!ok)
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return ok;
}

bool
panvk_per_arch(cmd_alloc_part_loop)(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_pre_rast_draw *draw,
                                    const void *loop, size_t size)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_api_draw *api = &draw->api;

   draw->loop = panvk_pool_alloc_mem(&dev->mempools.rw,
                                     (struct panvk_pool_alloc_info){
                                        .size = size,
                                        .alignment = 64,
                                     });
   if (!panvk_priv_mem_check_alloc(draw->loop))
      return false;

   panvk_priv_mem_write_array(draw->loop, 0, uint8_t, size, ptr)
      memcpy(ptr, loop, size);

   if (!api->indirect_cmd)
      api->indirect_cmd = upload_draw_cmd(cmdbuf, api);

   return api->indirect_cmd != 0;
}

bool
panvk_per_arch(cmd_begin_part_batch)(struct panvk_cmd_buffer *cmdbuf,
                                     struct panvk_priv_mem loop, bool has_draw)
{
   if (!panvk_per_arch(cmd_begin_pass_batch)(cmdbuf))
      return false;

   panvk_priv_bo_ref(panvk_priv_mem_bo(loop));
   cmdbuf->cur_batch->pre_rast.loop = loop;
   cmdbuf->cur_batch->pre_rast.has_draw = has_draw;
   return true;
}

void
panvk_per_arch(cmd_flush_events)(struct panvk_cmd_buffer *cmdbuf)
{
   if (cmdbuf->cur_batch &&
       util_dynarray_num_elements(&cmdbuf->cur_batch->event_ops,
                                  struct panvk_cmd_event_op)) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   }
}

bool
panvk_per_arch(cmd_begin_pass_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *draw_batch = cmdbuf->cur_batch;
   const bool uses_poly_heap = cmdbuf->state.uses_poly_heap;

   if (!draw_batch)
      return false;

   cmdbuf->cur_batch = NULL;
   if (!panvk_per_arch(cmd_open_batch)(cmdbuf)) {
      cmdbuf->cur_batch = draw_batch;
      return false;
   }
   cmdbuf->cur_batch->pre_rast.draw_uses_poly_heap = uses_poly_heap;

   if (panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true) != VK_SUCCESS) {
      panvk_per_arch(cmd_end_part_batch)(cmdbuf, draw_batch);
      return false;
   }

   return true;
}

void
panvk_per_arch(cmd_end_part_batch)(struct panvk_cmd_buffer *cmdbuf,
                                   struct panvk_batch *draw_batch)
{
   const bool uses_poly_heap =
      cmdbuf->cur_batch->pre_rast.draw_uses_poly_heap;

   panvk_per_arch(cmd_close_batch)(cmdbuf);
   cmdbuf->cur_batch = draw_batch;
   cmdbuf->state.uses_poly_heap = uses_poly_heap;
}

VkResult
panvk_per_arch(cmd_prepare_pre_rast_descs)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_desc_info *info,
   struct panvk_shader_desc_state *state, struct pan_ptr *copy_desc)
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
      cmdbuf, info, &cmdbuf->state.gfx.desc_state, state, 0, copy_desc);
}

unsigned
panvk_per_arch(cmd_add_copy_desc_job)(struct panvk_batch *batch,
                                      const struct pan_ptr *job)
{
   if (!job->gpu)
      return 0;

   util_dynarray_append(&batch->jobs, job->cpu);
   return pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0,
                         0, job, false);
}

unsigned
panvk_per_arch(cmd_dispatch_stage)(struct panvk_cmd_buffer *cmdbuf,
                                   struct panvk_stage_dispatch *dispatch)
{
   const struct panvk_shader_variant *shader = dispatch->shader;
   const struct panvk_shader_desc_state *desc = dispatch->desc;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr push_uniforms;

   dispatch->job = 0;
   dispatch->push_uniforms = 0;

   /* An empty shader has no binary. Keep the first dependency. */
   if (!shader->bin_size)
      return dispatch->dep1;

   VkResult result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, shader, &push_uniforms, 1);
   if (result != VK_SUCCESS)
      return PANVK_JOB_ERROR;

   struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!job.gpu)
      return PANVK_JOB_ERROR;

   util_dynarray_append(&batch->jobs, job.cpu);

   pan_pack_work_groups_compute(
      pan_section_ptr(job.cpu, COMPUTE_JOB, INVOCATION), dispatch->count_x,
      dispatch->count_y, 1, shader->cs.local_size.x, 1, 1, false, false);

   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = util_logbase2_ceil(shader->cs.local_size.x + 1) + 2;
   }

   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(shader->rsd);
      cfg.attributes = dispatch->attributes;
      cfg.attribute_buffers = dispatch->attribute_bufs;
      cfg.thread_storage = batch->tls.gpu;
      cfg.uniform_buffers = desc->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = push_uniforms.gpu;
      cfg.textures = desc->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = desc->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }

   dispatch->job = job.gpu;
   dispatch->push_uniforms = push_uniforms.gpu;

   batch->tlsinfo.tls.size =
      MAX2(batch->tlsinfo.tls.size, shader->info.tls_size);

   return pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false,
                         dispatch->patched, dispatch->dep1, dispatch->dep2,
                         &job, false);
}

void
panvk_per_arch(sw_vs_id_addresses)(const struct panvk_stage_dispatch *dispatch,
                                   uint64_t *first_vertex,
                                   uint64_t *base_instance)
{
   const struct panvk_shader_variant *vs = dispatch->shader;

   *first_vertex = 0;
   *base_instance = 0;

   if (!dispatch->push_uniforms)
      return;

   if (shader_uses_sysval(vs, graphics, vs.first_vertex))
      *first_vertex =
         dispatch->push_uniforms +
         shader_remapped_sysval_offset(vs,
                                       sysval_offset(graphics, vs.first_vertex));

   if (shader_uses_sysval(vs, graphics, vs.base_instance))
      *base_instance =
         dispatch->push_uniforms +
         shader_remapped_sysval_offset(
            vs, sysval_offset(graphics, vs.base_instance));
}
