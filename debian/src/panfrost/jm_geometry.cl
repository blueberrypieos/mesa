/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"
#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "draw_helper.h"
#include "jm_geometry.h"
#include "pre_rast_job.h"

#if PAN_ARCH < 9

/* Local size of the emit kernel, and of the software vertex shader and the main
 * geometry shader
 */
#define EMIT_WG_SIZE   8
#define SHADER_WG_SIZE 8

static uint
gs_word_field(uint word, uint shift, uint bits)
{
   return (word >> shift) & BITFIELD_MASK(bits);
}

/* First count words of 4 primitives */
static uint4
gs_load_counts(global uint32_t *counts, uint count_words, uint prim)
{
   if (count_words == 1)
      return *(global uint4 *)&counts[prim];

   const uint4 a = *(global uint4 *)&counts[2 * prim];
   const uint4 b = *(global uint4 *)&counts[2 * prim + 4];

   return (uint4)(a.xz, b.xz);
}

/* Write the sums of indices and map entries of all unrolled primitives, and
 * return the last ones
 */
static uint2
gs_sum_counts(constant struct panlib_gs_params *p)
{
   global uint32_t *counts = p->counts;
   global uint32_t *sums = p->sums;
   const uint32_t nr_prims = p->nr_prims;
   const uint32_t count_words = p->count_words;
   const uint32_t output_vertices = p->output_vertices;
   const bool split = p->split_vertices;
   uint2 sum = 0;

   for (uint32_t i = 0; i < nr_prims; i += 4) {
      uint4 count = gs_load_counts(counts, count_words, i);

      /* There are no primitives behind the last one */
      count &= as_uint4((uint4)(i, i + 1, i + 2, i + 3) < nr_prims);

      const uint4 indices = (count >> PANLIB_GS_COUNT_PRIMS_SHIFT) *
                            output_vertices;
      const uint4 entries =
         split ? indices : count & BITFIELD_MASK(PANLIB_GS_COUNT_BITS);

      const uint2 sum0 = sum + (uint2)(indices.x, entries.x);
      const uint2 sum1 = sum0 + (uint2)(indices.y, entries.y);
      const uint2 sum2 = sum1 + (uint2)(indices.z, entries.z);

      sum = sum2 + (uint2)(indices.w, entries.w);
      *(global uint4 *)&sums[2 * i] = (uint4)(sum0, sum1);
      *(global uint4 *)&sums[2 * i + 4] = (uint4)(sum2, sum);
   }

   return sum;
}

/* Words of the job header and of the primitive descriptor */
#define JOB_TYPE_WORD         4
#define JOB_TYPE_SHIFT        1
#define JOB_TYPE_BITS         7
#define PRIMITIVE_INDEX_COUNT 3

/*
 * Sum up the indices and the map entries of a small draw, and set the size of
 * its vertex and tiler jobs. All else in the jobs is known to the driver. The
 * buffers of counts and sums are aligned to 16 bytes and end at a multiple of 4
 * primitives.
 */
KERNEL(1)
panlib_gs_plan(constant struct panlib_gs_params *p,
               constant struct panlib_gs_job *jobs, uint32_t nr_jobs)
{
   const uint2 sum = gs_sum_counts(p);
   const uint32_t indices = sum.x;
   struct mali_invocation_packed invocation = {0};

   if (indices)
      pan_pack_work_groups_compute(&invocation, 1, sum.y, 1, 1, 1, 1, true,
                                   false);

   for (uint32_t i = 0; i < nr_jobs; i++) {
      global uint32_t *job = jobs[i].job;
      const uint32_t type = indices ? jobs[i].type : MALI_JOB_TYPE_NULL;
      const uint32_t invocation_word = jobs[i].invocation / 4;
      const uint32_t primitive_word = jobs[i].primitive / 4;

      job[JOB_TYPE_WORD] =
         (job[JOB_TYPE_WORD] & ~(BITFIELD_MASK(JOB_TYPE_BITS) << JOB_TYPE_SHIFT)) |
         (type << JOB_TYPE_SHIFT);

      if (!indices)
         continue;

      job[invocation_word] = invocation.opaque[0];
      job[invocation_word + 1] = invocation.opaque[1];

      if (primitive_word)
         job[primitive_word + PRIMITIVE_INDEX_COUNT] = indices - 1;
   }
}

/* What a pass allocates from the heap */
static ulong
gs_pass_size(global struct panlib_gs_loop *loop, ulong indices, ulong entries)
{
   return (indices * sizeof(uint32_t)) +
          (entries * (sizeof(struct panlib_gs_map_entry) +
                      (ulong)loop->varying_stride_B)) +
          (2 * PANLIB_GS_HEAP_ALIGN) + loop->varying_extra_B;
}

/* End of the pass that starts at a primitive. A pass has one primitive at
 * least, even one that is above the limits.
 */
static uint32_t
gs_pass_end(global struct panlib_gs_loop *loop, global uint32_t *sums,
            uint32_t nr_prims, uint32_t first, uint32_t heap_B)
{
   const uint32_t first_index = first ? sums[2 * first - 2] : 0;
   const uint32_t first_entry = first ? sums[2 * first - 1] : 0;
   uint32_t end = first + 1, last = nr_prims;

   while (end < last) {
      const uint32_t middle = end + (last - end + 1) / 2;
      const uint32_t indices = sums[2 * middle - 2] - first_index;
      const uint32_t entries = sums[2 * middle - 1] - first_entry;

      if (entries <= loop->max_vertices &&
          gs_pass_size(loop, indices, entries) <= heap_B)
         end = middle;
      else
         last = middle - 1;
   }

   return end;
}

/*
 * Sum up the indices and the map entries of a part, and count the passes that
 * panlib_gs_pass() will need for them.
 */
KERNEL(1)
panlib_gs_plan_part(constant struct panlib_gs_params *p,
                    global struct panlib_gs_loop *loop)
{
   global uint32_t *sums = p->sums;
   const uint32_t nr_prims = p->nr_prims;
   const uint2 sum = gs_sum_counts(p);
   uint32_t passes = 0, max_indices = 0;
   uint32_t first = 0, first_index = 0, first_entry = 0;
   ulong pass_B = 0;

   while (sum.x && first < nr_prims) {
      const uint32_t end =
         gs_pass_end(loop, sums, nr_prims, first, loop->part.max_heap_B);
      const uint32_t indices = sums[2 * end - 2] - first_index;
      const uint32_t entries = sums[2 * end - 1] - first_entry;

      passes++;
      pass_B = max(pass_B, gs_pass_size(loop, indices, entries));
      max_indices = max(max_indices, indices);
      first = end;
      first_index += indices;
      first_entry += entries;
   }

   loop->part.passes = passes * DIV_ROUND_UP(loop->layers, loop->pass_layers);
   loop->part.pass_B = min(pass_B, (ulong)UINT32_MAX);
   loop->part.pass_indices = max_indices;
}

/* Heap memory of a pass with some primitives of PANVK_GS_SHAPE_STATIC */
static ulong
gs_static_pass_size(global struct panlib_gs_loop *loop, uint32_t prims)
{
   return ((ulong)prims * loop->static_padded * loop->varying_stride_B) +
          loop->varying_extra_B;
}

/*
 * Set up the next pass: allocate the vertex map and the index buffer, and write
 * the indexed draw of each layer, the index range and the size of the emit job.
 * There is one draw for all layers if a pass has all of them.
 */
KERNEL(1)
panlib_gs_pass(
   global struct panlib_gs_params *p, global struct panlib_gs_loop *loop,
   global struct poly_indirect_draw *draws,
   global struct libpan_draw_helper_index_min_max_result *index_range,
   constant struct panlib_gs_targets *targets)
{
   global uint32_t *sums = p->sums;
   const uint32_t static_vertices = loop->static_vertices;
   const uint32_t nr_prims = p->nr_prims;
   const uint32_t heap_B =
      min(loop->part.max_heap_B, loop->part.heap.size - 1);

   /* More primitives of the current pass, for a draw to several viewports */
   const bool same = loop->view_prim != 0;
   const uint32_t first_layer = same ? loop->view_layer : loop->pass_layer;
   uint32_t first = loop->pass_first, end = loop->pass_end;

   /* The next layers of the same primitives, or the next primitives */
   if (!first_layer && !same) {
      first = end;

      if (static_vertices) {
         end = min(first + loop->static_prims, nr_prims);
         while (end > first + 1 &&
                gs_static_pass_size(loop, end - first) > heap_B)
            end = first + (end - first) / 2;
      } else {
         end = gs_pass_end(loop, sums, nr_prims, first, heap_B);
      }

      loop->pass_first = first;
      loop->pass_end = end;
   }

   const uint32_t end_layer =
      min(first_layer + loop->pass_layers, loop->layers);

   loop->view_layer = first_layer;
   loop->pass_layer = end_layer < loop->layers ? end_layer : 0;
   loop->part.pass_more = end < nr_prims || end_layer < loop->layers;
   loop->part.heap.bottom = 0;

   struct poly_indirect_draw draw = {0};

   if (static_vertices) {
      p->vertex_out =
         loop->vertex_out + ((ulong)first * p->slots * p->vertex_stride_B);
      draw.index_count = loop->static_indices;
      draw.instance_count = end - first;
      index_range->min = 0;
      index_range->max = static_vertices - 1;
   } else {
      const uint32_t first_index = first ? sums[2 * first - 2] : 0;
      const uint32_t first_entry = first ? sums[2 * first - 1] : 0;
      const uint32_t indices = sums[2 * end - 2] - first_index;
      const uint32_t entries = sums[2 * end - 1] - first_entry;

      if (indices) {
         p->map = poly_heap_alloc(&loop->part.heap,
                                  entries * sizeof(struct panlib_gs_map_entry),
                                  PANLIB_GS_HEAP_ALIGN);

         /* The draw has no index buffer address, because the memory of a pass
          * can move. GPU addresses have 32 bits here.
          */
         draw.index_count = indices;
         draw.instance_count = 1;
         loop->index_offset_B =
            poly_heap_alloc_offs(&loop->part.heap, indices * sizeof(uint32_t),
                                 PANLIB_GS_HEAP_ALIGN);
         draw.first_index =
            ((uintptr_t)loop->part.heap.base + loop->index_offset_B) /
            sizeof(uint32_t);
      }

      index_range->min = indices ? 0 : 1;
      index_range->max = indices ? entries - 1 : 0;
      panlib_pack_compute_job(
         targets->emit_job,
         indices && !same ? DIV_ROUND_UP(end - first, EMIT_WG_SIZE) : 0, 1,
         EMIT_WG_SIZE);
   }

   const uint32_t nr_draws = loop->pass_layers < loop->layers ? loop->layers : 1;
   const uint32_t index_count = draw.index_count;

   for (uint32_t i = 0; i < nr_draws; i++) {
      const bool drawn = nr_draws == 1 || (i >= first_layer && i < end_layer);

      draws[i].index_count = drawn ? index_count : 0;
      draws[i].instance_count = drawn ? draw.instance_count : 0;
      draws[i].first_index = draw.first_index;
      draws[i].zeros[0] = 0;
      draws[i].zeros[1] = 0;
   }
}

/* Vertex of a primitive, counted back from the last one. An odd triangle of a
 * strip has two vertices swapped, and keeps its provoking vertex.
 */
static uint
gs_vertex_back(uint output_vertices, uint vert, bool odd, bool provoking_last)
{
   if (odd) {
      if (provoking_last)
         vert = vert == 2 ? 2 : 1 - vert;
      else
         vert = vert == 0 ? 0 : 3 - vert;
   }

   return output_vertices - 1 - vert;
}

/* Write a struct panlib_gs_map_entry at once */
static void
gs_store_entry(global struct panlib_gs_map_entry *entry, uint slot, uint layer,
               uint viewport)
{
   *(global uint2 *)entry = (uint2)(slot, layer | (viewport << 16));
}

/*
 * Write the vertex map and the list of indices, for one unrolled primitive in
 * each invocation. The index buffer of a draw that is done in parts is in the
 * memory of the pass. Each pass counts from 0.
 */
KERNEL(EMIT_WG_SIZE)
panlib_gs_emit(constant struct panlib_gs_params *p,
               global uint32_t *index_buffer,
               constant struct panlib_gs_loop *loop)
{
   const uint32_t first = loop ? loop->pass_first : 0;
   const uint32_t prim = first + cl_global_id.x;

   if (prim >= (loop ? loop->pass_end : p->nr_prims))
      return;

   global uint32_t *sums = p->sums;
   uint32_t index = prim ? sums[2 * prim - 2] : 0;
   uint32_t entry = prim ? sums[2 * prim - 1] : 0;

   if (sums[2 * prim] == index)
      return;

   if (loop)
      index_buffer = (global uint32_t *)((uintptr_t)loop->part.heap.base +
                                         loop->index_offset_B);

   if (first) {
      index -= sums[2 * first - 2];
      entry -= sums[2 * first - 1];
   }

   const uint32_t vertices = p->counts[prim * p->count_words] &
                             BITFIELD_MASK(PANLIB_GS_COUNT_BITS);
   const uint32_t output_vertices = p->output_vertices;
   const uint32_t first_slot = prim * p->slots;
   const bool provoking_last = p->provoking_last;
   const bool split = p->split_vertices;
   global uint32_t *words = p->words + first_slot;
   global struct panlib_gs_map_entry *map = p->map;

   for (uint32_t i = 0; i < vertices; i++) {
      const uint32_t word = words[i];

      if (gs_word_field(word, PANLIB_GS_WORD_STREAM_SHIFT,
                        PANLIB_GS_WORD_STREAM_BITS) != 0)
         continue;

      if (!split)
         gs_store_entry(&map[entry + i], first_slot + i, 0, 0);

      if (!(word & PANLIB_GS_WORD_PRIM))
         continue;

      const bool odd = word & PANLIB_GS_WORD_ODD;

      if (split) {
         const uint32_t provoking =
            words[i - gs_vertex_back(output_vertices,
                                     provoking_last ? output_vertices - 1 : 0,
                                     odd, provoking_last)];
         const uint32_t layer =
            gs_word_field(provoking, PANLIB_GS_WORD_LAYER_SHIFT,
                          PANLIB_GS_WORD_LAYER_BITS);
         const uint32_t viewport =
            gs_word_field(provoking, PANLIB_GS_WORD_VIEWPORT_SHIFT,
                          PANLIB_GS_WORD_VIEWPORT_BITS);

         for (uint32_t v = 0; v < output_vertices; v++) {
            const uint32_t back =
               gs_vertex_back(output_vertices, v, odd, provoking_last);

            gs_store_entry(&map[entry], first_slot + i - back, layer, viewport);
            index_buffer[index++] = entry++;
         }
      } else {
         for (uint32_t v = 0; v < output_vertices; v++) {
            const uint32_t back =
               gs_vertex_back(output_vertices, v, odd, provoking_last);

            index_buffer[index++] = entry + i - back;
         }
      }
   }
}

/*
 * Divide the primitives of a draw to several viewports between the tiler jobs.
 * Each primitive has its own vertices, in the order of the primitives, so the
 * indices are 0, 1, 2 and so on.
 *
 * Separate viewports have one slot each, and the indices are sorted. Otherwise
 * a slot has the primitives up to the next one with another viewport, and what
 * does not fit in the slots is left for another pass. A primitive with a
 * viewport that is not set has a position outside of all of them.
 */
KERNEL(1)
panlib_gs_views(
   constant struct panlib_gs_params *p, global struct panlib_gs_views *views,
   global uint32_t *index_buffer, global struct panlib_gs_loop *loop,
   global struct libpan_draw_helper_index_min_max_result *index_range)
{
   global uint32_t *sums = p->sums;
   const uint32_t output_vertices = p->output_vertices;
   const uint32_t count = min(views->count, (uint32_t)PANLIB_GS_VIEW_SLOTS);
   const uint32_t first = loop ? loop->pass_first : 0;
   const uint32_t end = loop ? loop->pass_end : p->nr_prims;
   const uint32_t indices =
      sums[2 * end - 2] - (first ? sums[2 * first - 2] : 0);
   const uint32_t prims = indices / output_vertices;
   global struct panlib_gs_map_entry *map = p->map;
   global struct panlib_gs_view_slot *slots = views->slots;

   for (uint32_t s = 0; s < PANLIB_GS_VIEW_SLOTS; s++)
      slots[s].index_count = 0;

   if (views->separate) {
      uint32_t sum = 0;

      if (loop)
         index_buffer = (global uint32_t *)((uintptr_t)loop->part.heap.base +
                                            loop->index_offset_B);

      for (uint32_t i = 0; i < prims; i++) {
         const uint32_t viewport = map[i * output_vertices].viewport;

         if (viewport < count)
            slots[viewport].index_count += output_vertices;
      }

      for (uint32_t s = 0; s < count; s++) {
         slots[s].viewport = s;
         slots[s].first_index = sum;
         sum += slots[s].index_count;
         slots[s].index_count = 0;
      }

      for (uint32_t i = 0; i < prims; i++) {
         const uint32_t viewport = map[i * output_vertices].viewport;

         if (viewport >= count)
            continue;

         const uint32_t index =
            slots[viewport].first_index + slots[viewport].index_count;

         slots[viewport].index_count += output_vertices;
         for (uint32_t v = 0; v < output_vertices; v++)
            index_buffer[index + v] = (i * output_vertices) + v;
      }
   } else {
      uint32_t nr_slots = 0, i = loop ? loop->view_prim : 0;
      uint32_t current = 0, slot_first = 0, slot_end = 0;

      for (; i < prims; i++) {
         const uint32_t viewport = map[i * output_vertices].viewport;

         if (viewport >= count)
            continue;

         if (!nr_slots || current != viewport) {
            if (nr_slots)
               slots[nr_slots - 1].index_count = slot_end - slot_first;

            if (nr_slots == PANLIB_GS_VIEW_SLOTS)
               break;

            current = viewport;
            slot_first = i * output_vertices;
            slots[nr_slots].viewport = viewport;
            slots[nr_slots].first_index = slot_first;
            nr_slots++;
         }

         slot_end = (i + 1) * output_vertices;
      }

      if (nr_slots)
         slots[nr_slots - 1].index_count = slot_end - slot_first;

      if (loop) {
         loop->view_prim = i < prims ? i : 0;
         if (i < prims)
            loop->part.pass_more = true;

         /* Only the vertices of this pass */
         if (nr_slots) {
            index_range->min = slots[0].first_index;
            index_range->max = slot_end - 1;
         }
      }
   }
}

/* Words of a tiler job */
#define TILER_JOB_WORDS      64
#define TILER_JOB_FIRST_WORD 8
#define TILER_INDEX_COUNT    13
#define TILER_INDICES        14
#define TILER_PUSH_UNIFORMS  44
#define TILER_VIEWPORT       56

static_assert(pan_size(TILER_JOB) == 4 * TILER_JOB_WORDS, "tiler job");
static_assert(pan_section_offset(TILER_JOB, INVOCATION) ==
                 4 * TILER_JOB_FIRST_WORD,
              "words after the header");
static_assert(pan_section_offset(TILER_JOB, PRIMITIVE) + 12 ==
                 4 * TILER_INDEX_COUNT,
              "index count");
static_assert(pan_section_offset(TILER_JOB, DRAW) + 48 ==
                 4 * TILER_PUSH_UNIFORMS,
              "push uniforms");
static_assert(pan_section_offset(TILER_JOB, DRAW) + 96 == 4 * TILER_VIEWPORT,
              "viewport");

/*
 * Write the tiler jobs of one layer in each invocation. They are copies of the
 * first one, with the index range and the viewport of the slot.
 */
KERNEL(1)
panlib_gs_view_jobs(constant struct panlib_gs_views *views,
                    constant struct panlib_gs_view_jobs *layers)
{
   constant struct panlib_gs_view_jobs *layer = &layers[cl_global_id.x];
   global uint32_t *model = layer->jobs[0];
   const uint32_t model_type =
      (model[JOB_TYPE_WORD] >> JOB_TYPE_SHIFT) & BITFIELD_MASK(JOB_TYPE_BITS);
   const uint64_t indices =
      layer->indices ? layer->indices
                     : *(global uint64_t *)&model[TILER_INDICES];

   for (int s = PANLIB_GS_VIEW_SLOTS - 1; s >= 0; s--) {
      global uint32_t *job = layer->jobs[s];
      const struct panlib_gs_view_slot slot = views->slots[s];
      const bool drawn =
         slot.index_count && model_type != MALI_JOB_TYPE_NULL;
      const uint32_t type = drawn ? MALI_JOB_TYPE_TILER : MALI_JOB_TYPE_NULL;

      job[JOB_TYPE_WORD] =
         (job[JOB_TYPE_WORD] & ~(BITFIELD_MASK(JOB_TYPE_BITS) << JOB_TYPE_SHIFT)) |
         (type << JOB_TYPE_SHIFT);

      if (!drawn)
         continue;

      if (s) {
         for (uint32_t w = TILER_JOB_FIRST_WORD; w < TILER_JOB_WORDS; w += 4)
            *(global uint4 *)&job[w] = *(global uint4 *)&model[w];
      }

      job[TILER_INDEX_COUNT] = slot.index_count - 1;
      *(global uint64_t *)&job[TILER_INDICES] =
         indices + ((ulong)slot.first_index * sizeof(uint32_t));
      *(global uint64_t *)&job[TILER_VIEWPORT] =
         views->descs + ((ulong)slot.viewport * views->descs_stride_B);
      if (layer->push_uniforms_stride_B)
         *(global uint64_t *)&job[TILER_PUSH_UNIFORMS] =
            layer->push_uniforms +
            ((ulong)slot.viewport * layer->push_uniforms_stride_B);
   }
}

/* Lists of the vertices of a part */
struct gs_lists {
   /* Index of each vertex in the vertex buffers, for the vertex shader */
   global uint32_t *vertices;

   /* Number in that list, for each vertex of the primitives */
   global uint32_t *prims;
};

/* Last vertex of a strip that a primitive and the ones before it need. For the
 * primitive after the last one of a large draw it can be UINT32_MAX, which is
 * never a vertex.
 */
static uint32_t
gs_last_vertex(enum mesa_prim mode, uint32_t prim)
{
   const uint32_t vertices = mesa_vertices_per_prim(mode);

   switch (mode) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return prim + vertices - 1;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return 2 * prim + 5;
   default:
      return add_sat(prim * vertices, vertices - 1);
   }
}

/* First vertex that a primitive uses. A fan always uses vertex 0 too. */
static uint32_t
gs_first_vertex(enum mesa_prim mode, uint32_t prim)
{
   switch (mode) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return prim;
   case MESA_PRIM_TRIANGLE_FAN:
      return prim ? prim + 1 : 0;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return prim ? 2 * prim - 2 : 0;
   default:
      return prim * mesa_vertices_per_prim(mode);
   }
}

/*
 * Read the indices of an instance from the start of the next part, and write
 * the lists of the part. It ends when it has enough primitives or has read
 * enough indices. Returns whether that was the end of the instance.
 *
 * Only vertices that a primitive uses are in the list. The strip that goes on
 * from the last part starts with the vertices that its next primitive needs.
 */
static bool
gs_unroll(global struct panlib_gs_params *p,
          global struct panlib_gs_loop *loop, struct gs_lists *lists,
          uint64_t index_buffer, uint32_t range_el, uint32_t index_size_B,
          uint32_t first_index, uint32_t count, uint32_t *out_vertices,
          uint32_t *out_prims)
{
   const enum mesa_prim mode = (enum mesa_prim)p->input_topology;
   const uint32_t prim_vertices = mesa_vertices_per_prim(mode);
   const bool fan = mode == MESA_PRIM_TRIANGLE_FAN;
   const bool strip_adj = mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
   const bool restart = loop->restart;
   const uint32_t restart_index = BITFIELD_MASK(8 * index_size_B);
   const uint32_t max_prims = loop->max_prims;
   uint32_t start = loop->next_index, prim = loop->strip_prims;
   uint32_t vertices = 0, prims = 0, budget = loop->max_indices;

   while (start < count) {
      const uint32_t first = gs_first_vertex(mode, prim);

      /* Vertex v of the strip is at base + v. Vertex 0 of a fan that goes on is
       * in front of the others.
       */
      const uint32_t center = vertices;
      const bool add_center = fan && prim;
      const uint32_t base = vertices + (add_center ? 1 : 0) - first;
      uint32_t next = first, used = first;
      bool ended = false;

      if (prims == max_prims || !budget) {
         loop->next_index = start;
         loop->strip_prims = prim;
         *out_vertices = vertices;
         *out_prims = prims;
         return false;
      }

      while (true) {
         const uint32_t needed = gs_last_vertex(mode, prim);

         /* The last primitive of such a strip is different */
         const uint32_t wanted = add_sat(needed, strip_adj ? 2u : 0u);

         while (next <= wanted && !ended) {
            const uint32_t position = start + next;
            uint32_t index = position;

            if (position >= count) {
               ended = true;
               break;
            }

            if (index_size_B) {
               const ulong element = (ulong)first_index + position;

               index = element < range_el
                          ? poly_load_index(index_buffer, range_el, element,
                                            index_size_B)
                          : 0;
               if (restart && index == restart_index) {
                  ended = true;
                  break;
               }
            }

            lists->vertices[base + next] = index;
            next++;
         }

         if (next <= needed || prims == max_prims)
            break;

         const uint32_t strip_end = prim + (next > wanted ? 2 : 1);

         for (uint32_t v = 0; v < prim_vertices; v++) {
            const uint32_t vertex = poly_vertex_id_for_topology(
               mode, !p->provoking_last, prim, v, strip_end);

            lists->prims[prims * prim_vertices + v] =
               fan && vertex == 0 ? center : base + vertex;
         }

         /* A middle primitive of a strip with adjacency uses one more vertex */
         used = needed + (strip_adj && next > wanted ? 2 : 1);
         prim++;
         prims++;
      }

      if (used > first) {
         if (add_center) {
            const ulong element = (ulong)first_index + start;

            lists->vertices[center] =
               !index_size_B ? start
               : element < range_el
                  ? poly_load_index(index_buffer, range_el, element,
                                    index_size_B)
                  : 0;
         }
         vertices = base + used;
      }

      if (next > gs_last_vertex(mode, prim)) {
         /* Out of room in the middle of a strip */
         loop->next_index = start;
         loop->strip_prims = prim;
         *out_vertices = vertices;
         *out_prims = prims;
         return false;
      }

      budget -= min(budget, next - first + 1);
      start += min(next, count - start - 1) + 1;
      prim = 0;
   }

   loop->next_index = 0;
   loop->strip_prims = 0;
   *out_vertices = vertices;
   *out_prims = prims;
   return true;
}

static ulong
gs_align(ulong size_B)
{
   return align64(size_B, PANLIB_GS_HEAP_ALIGN);
}

/* Allocate the buffers of the main shader and of the plan kernel for a part,
 * and vs_B bytes in front of them. Returns the address of these.
 */
static global uchar *
gs_alloc_part(global struct panlib_gs_params *p, global struct poly_heap *heap,
              global struct panlib_gs_loop *loop, ulong vs_B)
{
   const uint32_t sum_prims = align(p->nr_prims, 4);
   const ulong slots = (ulong)p->nr_prims * p->slots;
   const ulong vertex_B = gs_align(slots * p->vertex_stride_B);
   const ulong words_B = gs_align(slots * sizeof(uint32_t));
   const ulong counts_B =
      gs_align((ulong)sum_prims * p->count_words * sizeof(uint32_t));
   const ulong sums_B = gs_align((ulong)sum_prims * 2 * sizeof(uint32_t));
   const ulong streams_B =
      p->has_stream_sums ? gs_align((ulong)sum_prims * 4 * sizeof(uint32_t)) : 0;
   global uchar *start = poly_heap_alloc(
      heap, vs_B + vertex_B + words_B + counts_B + sums_B + streams_B,
      PANLIB_GS_HEAP_ALIGN);
   global uchar *blob = start + vs_B;

   p->vertex_out = blob;
   loop->vertex_out = blob;
   blob += vertex_B;
   p->words = (global uint32_t *)blob;
   blob += words_B;
   p->counts = (global uint32_t *)blob;
   blob += counts_B;
   p->sums = (global uint32_t *)blob;
   blob += sums_B;
   p->stream_sums = p->has_stream_sums ? (global uint32_t *)blob : 0;

   return start;
}

static void
gs_start_passes(global struct panlib_gs_loop *loop, uint32_t nr_prims)
{
   /* The plan kernel counts the passes of the other shape */
   loop->pass_first = 0;
   loop->pass_end = 0;
   loop->pass_layer = 0;
   loop->view_prim = 0;
   loop->part.passes = 0;
   loop->part.pass_B = 0;
   loop->part.pass_indices = 0;

   if (nr_prims && loop->static_vertices && !loop->no_raster) {
      const uint32_t pass_prims = min(nr_prims, loop->static_prims);

      loop->part.passes = DIV_ROUND_UP(nr_prims, loop->static_prims) *
                          DIV_ROUND_UP(loop->layers, loop->pass_layers);
      loop->part.pass_B = min(gs_static_pass_size(loop, pass_prims),
                              (ulong)UINT32_MAX);
      loop->part.pass_indices = pass_prims * loop->static_indices * 3;
   }
}

/*
 * Set up the next part of a draw that is done in parts: read the draw command,
 * allocate the buffers of the shaders and of the plan kernel, fill in the
 * parameters and set the size of the jobs.
 *
 * A part is some whole instances, or some primitives of one instance.
 * index_size_B is zero for a non-indexed draw.
 */
KERNEL(1)
panlib_gs_setup(constant uint32_t *cmd, global struct panlib_gs_params *p,
                global struct panlib_sw_vs_params *vp,
                global struct poly_heap *heap, uint64_t index_buffer,
                uint32_t index_buffer_range_el, uint32_t index_size_B,
                global struct panlib_gs_loop *loop,
                constant struct panlib_gs_targets *targets)
{
   const enum mesa_prim mode = (enum mesa_prim)p->input_topology;
   const uint32_t count = cmd[0];
   const uint32_t draw_instances = count ? cmd[1] : 0;
   const uint32_t first_index = index_size_B ? cmd[2] : 0;
   const uint32_t first_prim = loop->next_prim;
   const uint32_t first_instance = loop->next_instance;
   const uint32_t max_prims = loop->max_prims;
   const uint32_t rest = draw_instances - first_instance;
   uint32_t prims = 0, instances = 0, vertices = 0, first_vertex = 0;
   uint32_t draw_prims = 0;
   bool last = true;

   heap->bottom = 0;
   vp->first_vertex = 0;
   p->input_indices = 0;

   if (!draw_instances) {
      /* Nothing to do */
   } else if (loop->unroll) {
      const uint32_t max_vertices =
         max_prims * mesa_vertices_per_prim(mode) + PANLIB_GS_EXTRA_VERTICES;
      struct gs_lists lists;

      lists.vertices = poly_heap_alloc(heap, max_vertices * sizeof(uint32_t),
                                       PANLIB_GS_HEAP_ALIGN);
      lists.prims = poly_heap_alloc(heap, max_vertices * sizeof(uint32_t),
                                    PANLIB_GS_HEAP_ALIGN);
      last = gs_unroll(p, loop, &lists, index_buffer, index_buffer_range_el,
                       index_size_B, first_index, count, &vertices, &prims);
      p->input_indices = lists.prims;
      vp->poly.index_buffer = (uintptr_t)lists.vertices;
      vp->poly.index_buffer_range_el = vertices;
      vp->poly.index_size_B = sizeof(uint32_t);
   } else {
      draw_prims = u_decomposed_prims_for_vertices(mode, count);
      prims = min(draw_prims - first_prim, max_prims);
      last = first_prim + prims == draw_prims;

      if (prims) {
         /* The last vertex of a primitive in the middle of a strip */
         uint32_t end = gs_last_vertex(mode, first_prim + prims - 1) + 1;

         if (mode == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY && !last)
            end++;

         first_vertex = gs_first_vertex(mode, first_prim);
         vertices = end - first_vertex;
      }

      if (index_size_B) {
         const ulong element = (ulong)first_index + first_vertex;

         if (element < index_buffer_range_el) {
            vp->poly.index_buffer = index_buffer + (element * index_size_B);
            vp->poly.index_buffer_range_el = index_buffer_range_el - element;
         } else {
            vp->poly.index_buffer = (uintptr_t)&loop->zero;
            vp->poly.index_buffer_range_el = 0;
         }
      } else {
         vp->first_vertex = first_vertex;
      }
   }

   if (draw_instances && last && first_prim == 0) {
      /* The whole instance is in this part. Do as many as there is room for. */
      instances = prims ? min(rest, max_prims / prims) : rest;
      loop->next_instance = first_instance + instances;
   } else if (draw_instances) {
      instances = 1;
      loop->next_prim = last ? 0 : first_prim + prims;
      loop->next_instance = first_instance + (last ? 1 : 0);
   }

   /* The command buffer can be submitted again. The state for the next strip is
    * zero at the end of an instance.
    */
   loop->part.more = loop->next_instance < draw_instances;
   if (!loop->part.more) {
      loop->next_prim = 0;
      loop->next_instance = 0;
   }

   const uint32_t nr_prims = prims ? prims * instances : 0;

   p->prims = prims;
   p->draw_prims = draw_prims;
   p->first_prim = first_prim;
   p->first_vertex = first_vertex;
   p->nr_prims = nr_prims;

   if (nr_prims) {
      const ulong vs_B =
         gs_align(((ulong)vertices * instances * loop->vs_stride_B) +
                  PANLIB_GS_VS_EXTRA_B);

      vp->poly.output_buffer = (uintptr_t)gs_alloc_part(p, heap, loop, vs_B);
   }

   poly_vertex_params_set_draw(&vp->poly, vertices, instances);
   vp->first_instance = first_instance;

   if (targets->first_vertex)
      *targets->first_vertex = index_size_B ? cmd[3] : cmd[2];

   if (targets->base_instance)
      *targets->base_instance = index_size_B ? cmd[4] : cmd[3];

   panlib_pack_compute_job(targets->vs_job,
                           nr_prims ? DIV_ROUND_UP(vertices, SHADER_WG_SIZE) : 0,
                           instances, SHADER_WG_SIZE);
   panlib_pack_compute_job(targets->gs_job,
                           DIV_ROUND_UP(prims, SHADER_WG_SIZE), instances,
                           SHADER_WG_SIZE);
   panlib_pack_compute_job(targets->feedback_job,
                           DIV_ROUND_UP(nr_prims, SHADER_WG_SIZE), 1,
                           SHADER_WG_SIZE);

   gs_start_passes(loop, nr_prims);
}

/*
 * Set up the next part of a pass of the tessellator: some of its primitives.
 * They are a list, and the evaluation shader has run for its vertices.
 */
KERNEL(1)
panlib_gs_setup_tess(
   constant struct poly_indirect_draw *draw,
   constant struct libpan_draw_helper_index_min_max_result *index_range,
   global struct panlib_gs_params *p, global struct poly_heap *heap,
   global struct panlib_gs_loop *loop,
   constant struct panlib_gs_targets *targets)
{
   const uint32_t prim_vertices =
      mesa_vertices_per_prim((enum mesa_prim)p->input_topology);
   const uint32_t draw_prims =
      draw->instance_count ? draw->index_count / prim_vertices : 0;
   const uint32_t first_prim = loop->next_prim;
   const uint32_t prims = min(draw_prims - first_prim, loop->max_prims);
   const uint32_t end = first_prim + prims;

   loop->part.more = end < draw_prims;
   loop->next_prim = end < draw_prims ? end : 0;
   heap->bottom = 0;

   /* The draw has the address of the indices in units of an index */
   p->input_indices = (global uint32_t *)((uintptr_t)draw->first_index *
                                          sizeof(uint32_t)) +
                      (first_prim * prim_vertices);
   p->prims = prims;
   p->draw_prims = draw_prims;
   p->first_prim = first_prim;
   p->first_vertex = index_range->min;
   p->nr_prims = prims;

   if (prims)
      gs_alloc_part(p, heap, loop, 0);

   panlib_pack_compute_job(targets->gs_job,
                           DIV_ROUND_UP(prims, SHADER_WG_SIZE), 1,
                           SHADER_WG_SIZE);
   panlib_pack_compute_job(targets->feedback_job,
                           DIV_ROUND_UP(prims, SHADER_WG_SIZE), 1,
                           SHADER_WG_SIZE);
   gs_start_passes(loop, prims);
}

/*
 * Write the lines or triangles of a draw with adjacency as a list, for a draw
 * without a geometry shader. Each run reads at most max_vertices vertices, and
 * the driver runs it until loop->part.more is zero. If loop->draws is zero, the
 * list holds all primitives. Otherwise the list is drawn whenever it is full, and
 * at the end. The buffer holds at least one primitive.
 *
 * index_size_B is zero for a non-indexed draw.
 */
KERNEL(1)
panlib_unroll_adjacency(constant uint32_t *cmd,
                        global VkDrawIndexedIndirectCommand *out,
                        global uint32_t *list, uint32_t max_indices,
                        uint64_t index_buffer, uint32_t range_el,
                        uint32_t index_size_B, uint32_t mode, uint32_t restart,
                        uint32_t provoking_last,
                        global struct panlib_adjacency_loop *loop)
{
   const enum mesa_prim topology = (enum mesa_prim)mode;
   const bool lines = topology == MESA_PRIM_LINES_ADJACENCY ||
                      topology == MESA_PRIM_LINE_STRIP_ADJACENCY;
   const uint32_t vertices = lines ? 2 : 3;
   const uint32_t restart_index = BITFIELD_MASK(8 * index_size_B);
   const uint32_t count = cmd[0];
   const ulong first_index = index_size_B ? cmd[2] : 0;
   uint32_t i = loop->position, start = loop->start, prim = loop->prim;
   uint32_t total = loop->total;
   bool full = false;
   const uint32_t end = i + min(count - i, loop->max_vertices);

   for (; i < end; i++) {
      if (restart && first_index + i < range_el &&
          poly_load_index(index_buffer, range_el, first_index + i,
                          index_size_B) == restart_index) {
         start = i + 1;
         prim = 0;
         continue;
      }

      if (i - start < gs_last_vertex(topology, prim))
         continue;

      /* The next run goes on with this vertex */
      if (total + vertices > max_indices) {
         full = true;
         break;
      }

      for (uint32_t v = 0; v < vertices; v++) {
         /* The last primitive of a strip differs only in the other vertices */
         const uint32_t vertex = poly_vertex_id_for_topology(
            topology, !provoking_last, prim, lines ? v + 1 : 2 * v,
            UINT32_MAX);
         const uint32_t position = start + vertex;
         const ulong element = first_index + position;

         list[total++] = !index_size_B ? position
                         : element < range_el
                            ? poly_load_index(index_buffer, range_el, element,
                                              index_size_B)
                            : 0;
      }

      prim++;
   }

   const bool more = i < count;

   /* The command buffer can be submitted again */
   loop->position = more ? i : 0;
   loop->start = more ? start : 0;
   loop->prim = more ? prim : 0;
   loop->total = more && !full ? total : 0;
   loop->part.more = more;
   loop->part.passes = loop->draws && total && (full || !more) ? 1 : 0;
   loop->part.pass_indices = total;

   out->indexCount = total;
   out->instanceCount = cmd[1];
   out->firstIndex = 0;
   out->vertexOffset = index_size_B ? cmd[3] : cmd[2];
   out->firstInstance = index_size_B ? cmd[4] : cmd[3];
}

#endif
