/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"
#include "compiler/libcl/libcl_vk.h"
#include "poly/geometry.h"
#include "poly/prim.h"
#include "poly/tessellator.h"
#include "jm_feedback.h"
#include "jm_geometry.h"

#if PAN_ARCH < 9

#define COPY_WG_SIZE 8

/* Primitives of each stream that a geometry shader made of an input primitive
 */
static uint4
feedback_counts(constant struct panlib_gs_params *p, uint prim)
{
   global uint32_t *counts = p->counts + (prim * p->count_words);
   const uint32_t vertices = counts[0] & BITFIELD_MASK(PANLIB_GS_COUNT_BITS);
   uint4 prims = (uint4)(counts[0] >> PANLIB_GS_COUNT_PRIMS_SHIFT, 0, 0, 0);

   /* Several streams are points: each vertex is a primitive */
   if (p->count_words > 1) {
      prims.y = counts[1] & BITFIELD_MASK(PANLIB_GS_COUNT_BITS);
      prims.z = counts[1] >> PANLIB_GS_COUNT_PRIMS2_SHIFT;
      prims.w = vertices - prims.x - prims.y - prims.z;
   }

   return prims;
}

/*
 * Decide where a draw or a part of one goes in the buffers, move the offsets
 * for the next one and add to the queries. These jobs run one after the other,
 * in the order of the draws.
 *
 * Only whole primitives are written. A stream stops at the first of its buffers
 * that is full.
 */
KERNEL(1)
panlib_feedback_plan(constant struct panlib_gs_params *p,
                     global struct panlib_feedback *fb)
{
   const uint32_t nr_prims = p->nr_prims;
   global uint32_t *sums = p->stream_sums;
   uint32_t prims[PANLIB_FEEDBACK_STREAMS] = {0};
   uint32_t written[PANLIB_FEEDBACK_STREAMS];

   if (!fb->counted) {
      prims[0] = nr_prims * fb->prims_per_input;
   } else {
      uint4 sum = 0;

      for (uint32_t i = 0; i < nr_prims; i++) {
         sum += feedback_counts(p, i);
         if (sums)
            *(global uint4 *)&sums[4 * i] = sum;
      }

      prims[0] = sum.x;
      prims[1] = sum.y;
      prims[2] = sum.z;
      prims[3] = sum.w;
   }

   for (uint32_t s = 0; s < PANLIB_FEEDBACK_STREAMS; s++)
      written[s] = prims[s];

   u_foreach_bit(b, fb->buffers_written) {
      const uint32_t s = fb->buffer_streams[b];
      const uint32_t stride_B = fb->strides[b];
      const ulong room = (ulong)fb->sizes[b] + stride_B;
      const ulong used = (ulong)fb->offsets[b] + fb->output_ends[b];
      const uint32_t limit =
         room > used ? (room - used) / (stride_B * fb->output_vertices) : 0;

      written[s] = min(written[s], limit);
   }

   u_foreach_bit(b, fb->buffers_written) {
      fb->starts_B[b] = fb->offsets[b];
      fb->offsets[b] += written[fb->buffer_streams[b]] * fb->output_vertices *
                        fb->strides[b];
   }

   for (uint32_t s = 0; s < PANLIB_FEEDBACK_STREAMS; s++) {
      fb->written[s] = written[s];

      if (fb->stream_queries[s]) {
         fb->stream_queries[s][0] += written[s];
         fb->stream_queries[s][1] += prims[s];
      }

      if (fb->prim_queries[s])
         fb->prim_queries[s][0] += prims[s];
   }
}

static void
feedback_copy_vertex(constant struct panlib_feedback *fb, uint stream,
                     uint number, global uchar *vertex)
{
   global struct panlib_feedback_output *outputs = fb->outputs;

   for (uint32_t i = 0; i < fb->nr_outputs; i++) {
      const struct panlib_feedback_output output = outputs[i];

      if (fb->buffer_streams[output.buffer] != stream)
         continue;

      global uint32_t *src = (global uint32_t *)(vertex + output.src_offset_B);
      global uint32_t *dst =
         (global uint32_t *)(fb->buffers[output.buffer] +
                             fb->starts_B[output.buffer] +
                             ((ulong)number * fb->strides[output.buffer]) +
                             output.dst_offset_B);

      for (uint32_t w = 0; w < output.words; w++)
         dst[w] = src[w];
   }
}

/* Number of a vertex in the output of the last stage */
static uint
feedback_input_vertex(constant struct panlib_gs_params *p,
                      global struct poly_vertex_params *vertices, uint prim,
                      uint vert)
{
   const enum mesa_prim mode = (enum mesa_prim)p->input_topology;
   const uint32_t x = prim % p->prims;
   uint32_t vertex;

   if (p->input_indices)
      vertex = p->input_indices[(x * mesa_vertices_per_prim(mode)) + vert];
   else
      vertex = poly_vertex_id_for_topology(mode, true, p->first_prim + x, vert,
                                           p->draw_prims);

   /* Vertex 0 of a triangle fan is first in every part of a draw */
   return (vertex ? vertex - p->first_vertex : 0) +
          ((prim / p->prims) * vertices->verts_per_instance);
}

/* Vertex of an input primitive that is vertex v of the primitive in the buffer.
 * The vertices for adjacency are left out.
 */
static uint
feedback_primitive_vertex(enum mesa_prim mode, bool flip, uint v)
{
   switch (mode) {
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return v + 1;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return 2 * v;
   default:
      return flip && v ? 3 - v : v;
   }
}

/* Copy the vertices of the primitives that one input primitive gives */
KERNEL(COPY_WG_SIZE)
panlib_feedback_copy(constant struct panlib_gs_params *p,
                     constant struct panlib_feedback *fb)
{
   const uint32_t prim = cl_global_id.x;
   const uint32_t output_vertices = fb->output_vertices;

   if (prim >= p->nr_prims)
      return;

   if (fb->vertices) {
      global struct poly_vertex_params *vertices = fb->vertices;

      if (prim >= fb->written[0])
         return;

      for (uint32_t v = 0; v < output_vertices; v++) {
         const uint32_t vertex = feedback_input_vertex(
            p, vertices, prim,
            feedback_primitive_vertex((enum mesa_prim)p->input_topology,
                                      p->flip_winding, v));

         feedback_copy_vertex(
            fb, 0, (prim * output_vertices) + v,
            (global uchar *)(vertices->output_buffer +
                             ((ulong)vertex * fb->vertex_stride_B)));
      }

      return;
   }

   const uint32_t vertices = p->counts[prim * p->count_words] &
                             BITFIELD_MASK(PANLIB_GS_COUNT_BITS);
   const uint32_t first_slot = prim * p->slots;
   uint32_t next[PANLIB_FEEDBACK_STREAMS];

   for (uint32_t s = 0; s < PANLIB_FEEDBACK_STREAMS; s++)
      next[s] = prim ? p->stream_sums[(4 * prim) - 4 + s] : 0;

   for (uint32_t i = 0; i < vertices; i++) {
      const uint32_t word = p->words[first_slot + i];
      const uint32_t s = (word >> PANLIB_GS_WORD_STREAM_SHIFT) &
                         BITFIELD_MASK(PANLIB_GS_WORD_STREAM_BITS);

      if (!(word & PANLIB_GS_WORD_PRIM))
         continue;

      const uint32_t number = next[s]++;

      if (number >= fb->written[s])
         continue;

      /* An odd triangle of a strip starts with its first vertex and has the
       * others swapped
       */
      const bool odd = word & PANLIB_GS_WORD_ODD;

      for (uint32_t v = 0; v < output_vertices; v++) {
         const uint32_t vert = odd && v ? 3 - v : v;
         const uint32_t slot = first_slot + i - (output_vertices - 1 - vert);

         feedback_copy_vertex(
            fb, s, (number * output_vertices) + v,
            p->vertex_out + ((ulong)slot * p->vertex_stride_B));
      }
   }
}

/* Start a transform feedback. A counter address is zero for a buffer that
 * starts at its first byte.
 */
KERNEL(1)
panlib_feedback_begin(global uint32_t *offsets, constant uint32_t *counter0,
                      constant uint32_t *counter1, constant uint32_t *counter2,
                      constant uint32_t *counter3)
{
   offsets[0] = counter0 ? *counter0 : 0;
   offsets[1] = counter1 ? *counter1 : 0;
   offsets[2] = counter2 ? *counter2 : 0;
   offsets[3] = counter3 ? *counter3 : 0;
}

KERNEL(1)
panlib_feedback_end(constant uint32_t *offsets, global uint32_t *counter0,
                    global uint32_t *counter1, global uint32_t *counter2,
                    global uint32_t *counter3)
{
   if (counter0)
      *counter0 = offsets[0];
   if (counter1)
      *counter1 = offsets[1];
   if (counter2)
      *counter2 = offsets[2];
   if (counter3)
      *counter3 = offsets[3];
}

/* The command for a draw of the vertices that a counter says */
KERNEL(1)
panlib_feedback_draw(global VkDrawIndirectCommand *cmd,
                     constant uint32_t *counter, uint32_t counter_offset,
                     uint32_t stride_B, uint32_t instances,
                     uint32_t first_instance)
{
   const uint32_t bytes = *counter;

   cmd->vertexCount =
      bytes > counter_offset ? (bytes - counter_offset) / stride_B : 0;
   cmd->instanceCount = instances;
   cmd->firstVertex = 0;
   cmd->firstInstance = first_instance;
}

KERNEL(1)
panlib_query_add(global uint64_t *query, uint64_t value)
{
   *query += value;
}

/* Add the primitives of the tessellator, after the sizes of its patches are
 * summed up
 */
KERNEL(1)
panlib_query_add_tess(constant struct poly_tess_params *p,
                      global uint64_t *query, uint32_t prim_vertices)
{
   if (p->nr_patches)
      *query += p->counts[p->nr_patches - 1] / prim_vertices;
}

#endif
