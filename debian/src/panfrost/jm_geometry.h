/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_JM_GEOMETRY_H
#define PANLIB_JM_GEOMETRY_H

#include "compiler/libcl/libcl.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"
#include "pre_rast.h"

/* The geometry shader runs once for each input primitive, as a compute shader.
 * Invocation (x, y) runs primitive x of instance y. Its unrolled primitive is
 * y * prims + x. Each unrolled primitive has a fixed number of vertex slots.
 * Slot 0 of primitive p is p * slots. The emitted vertices are in the first
 * slots, in the order of the program, over all of its invocations.
 */

/* Vertex word, one for each slot. Bits that are not named are zero. */

/* The vertex completes a primitive with the ones before it */
#define PANLIB_GS_WORD_PRIM BITFIELD_BIT(0)

/* That primitive has an odd number in its strip */
#define PANLIB_GS_WORD_ODD BITFIELD_BIT(1)

#define PANLIB_GS_WORD_STREAM_SHIFT 2
#define PANLIB_GS_WORD_STREAM_BITS  2

/* Clamped to PANLIB_GS_MAX_VIEWPORTS, which is outside */
#define PANLIB_GS_WORD_VIEWPORT_SHIFT 4
#define PANLIB_GS_WORD_VIEWPORT_BITS  5

/* Clamped to PANLIB_GS_MAX_LAYERS, which is outside */
#define PANLIB_GS_WORD_LAYER_SHIFT 9
#define PANLIB_GS_WORD_LAYER_BITS  9

#define PANLIB_GS_MAX_VIEWPORTS 16
#define PANLIB_GS_MAX_LAYERS    256

/* Count word, one for each unrolled primitive: the number of vertices in all
 * streams, and the number of complete primitives in stream 0. With several
 * streams a second word follows with the primitives of streams 1 and 2.
 */
#define PANLIB_GS_COUNT_VERTICES_SHIFT 0
#define PANLIB_GS_COUNT_PRIMS_SHIFT    16
#define PANLIB_GS_COUNT_PRIMS1_SHIFT   0
#define PANLIB_GS_COUNT_PRIMS2_SHIFT   16
#define PANLIB_GS_COUNT_BITS           16

/* A vertex that is rasterised */
struct panlib_gs_map_entry {
   uint32_t slot;
   uint16_t layer;
   uint16_t viewport;
};
static_assert(sizeof(struct panlib_gs_map_entry) == 8,
              "panlib_gs_map_entry has 2 words");

/* Transform of a viewport */
struct panlib_gs_viewport {
   float scale[4];
   float offset[4];
};

/* Tiler jobs of a draw to several viewports. Each one has a range of the
 * primitives and one viewport. They run in this order.
 */
#define PANLIB_GS_VIEW_SLOTS 16

struct panlib_gs_view_slot {
   uint32_t first_index;
   uint32_t index_count;
   uint32_t viewport;
};

struct panlib_gs_views {
   /* Descriptors of the viewports */
   uint64_t descs;
   uint32_t descs_stride_B;
   uint32_t count;

   /* No two viewports have a pixel in common. The order of primitives in
    * different ones does not matter then, and each viewport has one slot.
    */
   uint32_t separate;
   uint32_t _pad;

   struct panlib_gs_view_slot slots[PANLIB_GS_VIEW_SLOTS];
};

/* The tiler jobs for one layer. The first one is complete, except for what the
 * slots decide.
 */
struct panlib_gs_view_jobs {
   DEVICE(uint32_t) jobs[PANLIB_GS_VIEW_SLOTS];

   /* Address of the indices of a small draw. Zero if a kernel writes it to the
    * first job in each pass.
    */
   uint64_t indices;

   /* Push uniforms of the fragment shader. The stride is not zero if each
    * viewport has its own.
    */
   uint64_t push_uniforms;
   uint32_t push_uniforms_stride_B;
   uint32_t _pad;
};

/* The list of a draw with adjacency and without a geometry shader, which is
 * written in parts
 */
struct panlib_adjacency_loop {
   struct panlib_part_loop part;

   /* Set by the driver: vertices of the draw that a part reads, and whether
    * the list can be drawn before it has all primitives
    */
   uint32_t max_vertices;
   uint32_t draws;

   /* Next vertex of the draw, first vertex of its strip, primitives of the strip
    * so far, and indices in the list. Zero before the first part.
    */
   uint32_t position;
   uint32_t start;
   uint32_t prim;
   uint32_t total;
};

/* What load_geometry_param_buffer_poly points to on Bifrost */
struct panlib_gs_params {
   /* Read by the main shader */

   /* Vertices of an input list, 32 bits each, for the primitives of one
    * instance. Zero if the topology says it.
    */
   DEVICE(uint32_t) input_indices;

   DEVICE(uchar) vertex_out;
   DEVICE(uint32_t) words;
   DEVICE(uint32_t) counts;

   /* enum mesa_prim */
   uint32_t input_topology;

   /* 1 if the last vertex of an input primitive is the provoking one */
   uint32_t provoking_last;

   /* Primitives of an instance in this part, and in the whole draw */
   uint32_t prims;
   uint32_t draw_prims;

   /* First primitive of this part, and first vertex in the vertex buffer.
    * Vertex v of the draw is at v - first_vertex, and vertex 0 is at 0.
    */
   uint32_t first_prim;
   uint32_t first_vertex;

   /* Read by the raster shader */
   DEVICE(struct panlib_gs_map_entry) map;
   DEVICE(struct panlib_gs_viewport) viewports;

   /* Read by the kernels */

   /* Two sums for each unrolled primitive, up to and including it: indices and
    * map entries
    */
   DEVICE(uint32_t) sums;

   uint32_t nr_prims;
   uint32_t slots;
   uint32_t vertex_stride_B;
   uint32_t count_words;

   /* 1, 2 or 3 */
   uint32_t output_vertices;

   /* Whether each primitive has its own map entries */
   uint32_t split_vertices;

   /* Behind tessellation, else zero. The primitives of a patch have its number.
    * Read by the main shader.
    */
   DEVICE(struct poly_tess_params) tess_params;

   /* For transform feedback: the primitives of each of the 4 streams, up to and
    * including each unrolled primitive. Zero if nothing is captured.
    */
   DEVICE(uint32_t) stream_sums;

   /* The tessellator writes the other winding than the program wants */
   uint32_t flip_winding;

   /* The parts need memory for stream_sums */
   uint32_t has_stream_sums;
};

/* A job of a small draw. The plan kernel sets its type and its counts. The
 * offsets are in bytes from the start of the job, and zero for a job without a
 * primitive descriptor.
 */
struct panlib_gs_job {
   DEVICE(uint32_t) job;
   uint32_t type;
   uint16_t invocation;
   uint16_t primitive;
};

/* A draw that is done in parts */
struct panlib_gs_loop {
   struct panlib_part_loop part;

   /* Vertex memory of this part */
   DEVICE(uchar) vertex_out;

   /* Set by the driver: limits of a part. A part reads at most about
    * max_indices indices when it looks for restarts.
    */
   uint32_t max_prims;
   uint32_t max_indices;

   /* Write lists of the vertices that the primitives use, for draws with
    * primitive restart and for triangle fans
    */
   uint32_t unroll;
   uint32_t restart;

   /* Bytes for each vertex in the output of the vertex shader */
   uint32_t vs_stride_B;

   /* The shaders run only for their stores */
   uint32_t no_raster;

   /* Limits of a pass, and what it allocates from the heap for each vertex and
    * on top of that
    */
   uint32_t max_vertices;
   uint32_t varying_stride_B;
   uint32_t varying_extra_B;

   /* Layers that are drawn in all, and in one pass */
   uint32_t layers;
   uint32_t pass_layers;

   /* PANVK_GS_SHAPE_STATIC: indices and vertices of a primitive, vertices with
    * the padding of an instance, and how many primitives a pass has. Zero for
    * the other shape.
    */
   uint32_t static_indices;
   uint32_t static_vertices;
   uint32_t static_padded;
   uint32_t static_prims;

   /* Start of the next part. Zero before the first one. */
   uint32_t next_prim;
   uint32_t next_instance;

   /* The same for lists: the index where the strip of the next primitive
    * starts, and the primitives of that strip that are done
    */
   uint32_t next_index;
   uint32_t strip_prims;

   /* Unrolled primitives of the current pass, and the first layer of the next
    */
   uint32_t pass_first;
   uint32_t pass_end;
   uint32_t pass_layer;

   /* With several viewports: the first primitive that is rasterised in the next
    * pass if that has the same input primitives and layers as the current one,
    * else zero, and the first of these layers
    */
   uint32_t view_prim;
   uint32_t view_layer;

   /* Index buffer of the current pass, in the heap */
   uint32_t index_offset_B;

   /* What an index outside of an empty index buffer reads */
   uint32_t zero;
};

/* What the kernels of a draw that is done in parts write to besides the
 * parameters. An address is zero if there is nothing to write.
 */
struct panlib_gs_targets {
   /* Compute jobs */
   DEVICE(uint8_t) vs_job;
   DEVICE(uint8_t) gs_job;
   DEVICE(uint8_t) emit_job;
   DEVICE(uint8_t) feedback_job;

   /* Push uniforms of the vertex shader */
   DEVICE(uint32_t) first_vertex;
   DEVICE(uint32_t) base_instance;
};

/* Room in the heap for the vertices of a part that no primitive counts: the
 * ones before the first primitive, and the ones that are read ahead
 */
#define PANLIB_GS_EXTRA_VERTICES 16

/* An input that the vertex shader does not write is read from the next slot */
#define PANLIB_GS_VS_EXTRA_B 16

/* Alignment of the heap allocations of a part, and how many there are */
#define PANLIB_GS_HEAP_ALIGN  64
#define PANLIB_GS_PART_ALLOCS 7

#endif
