/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * Copyright 2024 Collabora Ltd.
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"
#include "genxml/gen_macros.h"
#include "lib/pan_encoder.h"
#include "poly/cl/tessellator.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "draw_helper.h"
#include "tessellation.h"

#if PAN_ARCH < 9

/* Local size of the software vertex shader and of the tessellators */
#define TESS_WG_SIZE 8

/* Alignment of the heap allocations made here */
#define TESS_HEAP_ALIGN 16

/* loop is zero for a draw that is done in one pass */
static uint
tess_first_patch(constant struct panlib_tess_loop *loop,
                 enum poly_tess_mode mode)
{
   return loop && mode != POLY_TESS_MODE_COUNT ? loop->pass_first : 0;
}

static bool
tess_skip_patch(constant struct poly_tess_params *p,
                constant struct panlib_tess_loop *loop, uint patch,
                enum poly_tess_mode mode)
{
   if (mode == POLY_TESS_MODE_COUNT)
      return patch >= p->nr_patches;

   return patch >= (loop ? loop->pass_end : p->nr_patches) || !p->index_buffer;
}

KERNEL(TESS_WG_SIZE)
panlib_tess_isoline(constant struct poly_tess_params *p,
                    constant struct panlib_tess_loop *loop,
                    enum poly_tess_mode mode__2)
{
   uint patch = tess_first_patch(loop, mode__2) + cl_global_id.x;

   if (!tess_skip_patch(p, loop, patch, mode__2))
      poly_tess_isoline_process(p, patch, mode__2);
}

KERNEL(TESS_WG_SIZE)
panlib_tess_tri(constant struct poly_tess_params *p,
                constant struct panlib_tess_loop *loop,
                enum poly_tess_mode mode__2)
{
   uint patch = tess_first_patch(loop, mode__2) + cl_global_id.x;

   if (!tess_skip_patch(p, loop, patch, mode__2))
      poly_tess_tri_process(p, patch, mode__2);
}

KERNEL(TESS_WG_SIZE)
panlib_tess_quad(constant struct poly_tess_params *p,
                 constant struct panlib_tess_loop *loop,
                 enum poly_tess_mode mode__2)
{
   uint patch = tess_first_patch(loop, mode__2) + cl_global_id.x;

   if (!tess_skip_patch(p, loop, patch, mode__2))
      poly_tess_quad_process(p, patch, mode__2);
}

static void
tess_write_draw(
   global struct poly_tess_params *p,
   global struct libpan_draw_helper_index_min_max_result *index_range,
   uint32_t indices, uint32_t first_index, uint32_t first_vertex,
   uint32_t vertices)
{
   global struct poly_indirect_draw *draw =
      (global struct poly_indirect_draw *)p->out_draws;

   draw->index_count = indices;
   draw->instance_count = indices ? 1 : 0;
   draw->first_index = first_index;
   draw->zeros[0] = 0;
   draw->zeros[1] = 0;

   index_range->min = indices ? first_vertex : 1;
   index_range->max = indices ? first_vertex + vertices - 1 : 0;
}

/*
 * Prefix sum the index and vertex counts of all patches, allocate the index
 * buffer and the domain points, and write the indexed draw and its index range.
 */
KERNEL(1)
panlib_prefix_sum_tess(
   global struct poly_tess_params *p,
   global struct libpan_draw_helper_index_min_max_result *index_range)
{
   global uint32_t *counts = p->counts;
   global uint32_t *vertex_counts = p->vertex_counts;
   global struct poly_heap *heap = p->heap;
   uint32_t nr_patches = p->nr_patches;
   ulong indices = 0, vertices = 0;

   for (uint32_t i = 0; i < nr_patches; i++) {
      indices += counts[i];
      vertices += vertex_counts[i];
      counts[i] = indices;
      vertex_counts[i] = vertices;
   }

   uint32_t first_index = 0;

   if (indices) {
      uint32_t index_offs = poly_heap_alloc_offs(
         heap, indices * sizeof(uint32_t), TESS_HEAP_ALIGN);
      uint32_t point_offs = poly_heap_alloc_offs(
         heap, vertices * sizeof(struct poly_tess_point), TESS_HEAP_ALIGN);

      p->index_buffer = (global uint32_t *)(heap->base + index_offs);
      p->patch_coord_buffer =
         (global struct poly_tess_point *)(heap->base + point_offs);
      first_index = index_offs / sizeof(uint32_t);
   } else {
      p->index_buffer = 0;
      p->patch_coord_buffer = 0;
   }

   tess_write_draw(p, index_range, indices, first_index, 0, vertices);
}

static void
tess_pack_job(global uint8_t *job, uint32_t num_x, uint32_t num_y,
              uint32_t size_x)
{
   if (!job)
      return;

   global struct mali_job_header_packed *header =
      (global struct mali_job_header_packed *)job;

   pan_unpack(header, JOB_HEADER, unpacked)
      ;

   pan_pack(header, JOB_HEADER, cfg) {
      memcpy(&cfg, &unpacked, sizeof(cfg));
      cfg.type = num_x && num_y ? MALI_JOB_TYPE_COMPUTE : MALI_JOB_TYPE_NULL;
   }

   if (num_x && num_y) {
      pan_pack_work_groups_compute(
         (global struct mali_invocation_packed *)(job + pan_section_offset(
                                                           COMPUTE_JOB,
                                                           INVOCATION)),
         num_x, num_y, 1, size_x, 1, 1, false, false);
   }
}

/* Heap memory of a pass */
static ulong
tess_pass_size(global struct panlib_tess_loop *loop, ulong indices,
               ulong vertices)
{
   return (indices * sizeof(uint32_t)) + TESS_HEAP_ALIGN +
          (vertices * (sizeof(struct poly_tess_point) +
                       (ulong)loop->varying_stride_B)) +
          TESS_HEAP_ALIGN + loop->varying_extra_B;
}

static bool
tess_pass_fits(global struct panlib_tess_loop *loop, ulong indices,
               ulong vertices)
{
   return vertices <= loop->max_vertices &&
          tess_pass_size(loop, indices, vertices) <= loop->max_heap_B;
}

/*
 * Set up the next part of a tessellated draw that is done in parts: read the
 * draw command, allocate the buffers of the vertex, tessellation control and
 * tessellator jobs, fill in the parameters and set the size of the jobs.
 *
 * A part is some whole instances, or some patches of one instance. index_size_B
 * is zero for a non-indexed draw.
 */
KERNEL(1)
panlib_tess_setup(constant uint32_t *cmd, global struct poly_tess_params *p,
                  global struct panlib_sw_vs_params *vp, uint64_t index_buffer,
                  uint32_t index_buffer_range_el, uint32_t index_size_B,
                  global struct panlib_tess_loop *loop,
                  constant struct panlib_tess_targets *targets)
{
   uint32_t patch_size = p->input_patch_size;
   uint32_t draw_patches = cmd[0] / patch_size;
   uint32_t draw_instances = draw_patches ? cmd[1] : 0;
   uint32_t first_patch = loop->next_patch;
   uint32_t first_instance = loop->next_instance;
   uint32_t patches = 0, instances = 0;

   if (draw_instances && draw_patches <= loop->max_patches) {
      patches = draw_patches;
      instances = min(draw_instances - first_instance,
                      loop->max_patches / draw_patches);
      loop->next_instance = first_instance + instances;
   } else if (draw_instances) {
      patches = min(draw_patches - first_patch, loop->max_patches);
      instances = 1;
      loop->next_patch = first_patch + patches;

      if (loop->next_patch == draw_patches) {
         loop->next_patch = 0;
         loop->next_instance = first_instance + 1;
      }
   }

   loop->more = loop->next_instance < draw_instances;

   /* The command buffer can be submitted again */
   if (!loop->more) {
      loop->next_patch = 0;
      loop->next_instance = 0;
   }

   uint32_t vertices = patches * patch_size;
   uint32_t first_vertex = first_patch * patch_size;
   uint32_t unrolled_patches = patches * instances;

   ulong tcs_B = (ulong)unrolled_patches * p->tcs_stride_el * 4;
   ulong counts_B = unrolled_patches * sizeof(uint32_t);
   ulong vs_B = (ulong)vertices * instances *
                util_bitcount64(vp->poly.outputs) * 16;

   p->patches_per_instance = patches;
   p->nr_patches = unrolled_patches;
   p->first_patch = first_patch;
   p->heap->bottom = 0;

   if (unrolled_patches) {
      global uchar *blob = poly_heap_alloc(
         p->heap, align64(vs_B, 16) + align64(tcs_B, 16) + 2 * counts_B,
         TESS_HEAP_ALIGN);

      vp->poly.output_buffer = (uintptr_t)blob;
      blob += align64(vs_B, 16);
      p->tcs_buffer = (global float *)blob;
      blob += align64(tcs_B, 16);
      p->counts = (global uint32_t *)blob;
      p->vertex_counts = (global uint32_t *)(blob + counts_B);
   }

   poly_vertex_params_set_draw(&vp->poly, vertices, instances);
   vp->first_instance = first_instance;

   if (index_size_B) {
      uint32_t first_index = cmd[2] + first_vertex;

      vp->first_vertex = 0;
      vp->poly.index_buffer =
         index_buffer + ((ulong)first_index * index_size_B);
      vp->poly.index_buffer_range_el =
         poly_index_buffer_range_el(index_buffer_range_el, first_index);
   } else {
      vp->first_vertex = first_vertex;
   }

   if (targets->first_vertex)
      *targets->first_vertex = index_size_B ? cmd[3] : cmd[2];

   if (targets->base_instance)
      *targets->base_instance = index_size_B ? cmd[4] : cmd[3];

   tess_pack_job(targets->vs_job, DIV_ROUND_UP(vertices, TESS_WG_SIZE),
                 instances, TESS_WG_SIZE);
   tess_pack_job(targets->tcs_job, patches, instances, p->output_patch_size);
   tess_pack_job(targets->count_job,
                 DIV_ROUND_UP(unrolled_patches, TESS_WG_SIZE), 1, TESS_WG_SIZE);
}

/*
 * Prefix sum the index and vertex counts of all patches and count the passes
 * that panlib_tess_pass() will need for them.
 */
KERNEL(1)
panlib_tess_plan(global struct poly_tess_params *p,
                 global struct panlib_tess_loop *loop)
{
   global uint32_t *counts = p->counts;
   global uint32_t *vertex_counts = p->vertex_counts;
   uint32_t nr_patches = p->nr_patches;
   ulong indices = 0, vertices = 0, pass_indices = 0, pass_vertices = 0;
   ulong heap_B = 0, max_indices = 0, patch_B = 0;
   uint32_t passes = 0;

   for (uint32_t i = 0; i < nr_patches; i++) {
      uint32_t patch_indices = counts[i], patch_vertices = vertex_counts[i];

      if (!passes || !tess_pass_fits(loop, pass_indices + patch_indices,
                                     pass_vertices + patch_vertices)) {
         passes++;
         pass_indices = 0;
         pass_vertices = 0;
      }

      patch_B = max(patch_B, tess_pass_size(loop, patch_indices, patch_vertices));
      pass_indices += patch_indices;
      pass_vertices += patch_vertices;
      indices += patch_indices;
      vertices += patch_vertices;
      counts[i] = indices;
      vertex_counts[i] = vertices;

      heap_B = max(heap_B, tess_pass_size(loop, pass_indices, pass_vertices));
      max_indices = max(max_indices, pass_indices);
   }

   loop->passes = indices ? passes : 0;
   loop->pass_B = min(heap_B, (ulong)UINT32_MAX);
   loop->pass_indices = max_indices;
   loop->patch_B = min(patch_B, (ulong)UINT32_MAX);
   loop->nr_patches = nr_patches;
   loop->pass_first = 0;
   loop->pass_end = 0;
}

/*
 * Set up the next pass over patches that panlib_tess_plan() has counted:
 * allocate the index buffer and the domain points, and write the indexed draw,
 * its index range and the size of the tessellator job.
 */
KERNEL(1)
panlib_tess_pass(
   global struct poly_tess_params *p, global struct panlib_tess_loop *loop,
   global struct libpan_draw_helper_index_min_max_result *index_range,
   constant struct panlib_tess_targets *targets)
{
   uint32_t first = loop->pass_end, end = first;
   uint32_t first_index = first ? p->counts[first - 1] : 0;
   uint32_t first_vertex = first ? p->vertex_counts[first - 1] : 0;
   uint32_t indices = 0, vertices = 0;

   while (end < p->nr_patches) {
      uint32_t next_indices = p->counts[end] - first_index;
      uint32_t next_vertices = p->vertex_counts[end] - first_vertex;

      if (!tess_pass_fits(loop, next_indices, next_vertices) ||
          tess_pass_size(loop, next_indices, next_vertices) >= loop->heap.size)
         break;

      indices = next_indices;
      vertices = next_vertices;
      end++;
   }

   loop->pass_first = first;
   loop->pass_end = end;
   loop->heap.bottom = 0;

   uint64_t index_addr = 0;

   p->index_buffer = 0;
   p->patch_coord_buffer = 0;

   if (indices) {
      global uchar *index_mem = poly_heap_alloc(
         &loop->heap, indices * sizeof(uint32_t), TESS_HEAP_ALIGN);
      global uchar *point_mem = poly_heap_alloc(
         &loop->heap, vertices * sizeof(struct poly_tess_point),
         TESS_HEAP_ALIGN);

      index_addr = (uintptr_t)index_mem;

      /* Indices and vertices are numbered over all passes */
      p->index_buffer = (global uint32_t *)index_mem - first_index;
      p->patch_coord_buffer =
         (global struct poly_tess_point *)point_mem - first_vertex;
   }

   /* The draw has no index buffer address, because the memory of a pass can move.
    * GPU addresses have 32 bits here.
    */
   tess_write_draw(p, index_range, indices, index_addr / sizeof(uint32_t),
                   first_vertex, vertices);
   tess_pack_job(targets->emit_job,
                 indices ? DIV_ROUND_UP(end - first, TESS_WG_SIZE) : 0, 1,
                 TESS_WG_SIZE);
}

#endif
