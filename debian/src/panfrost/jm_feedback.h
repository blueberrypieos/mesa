/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_JM_FEEDBACK_H
#define PANLIB_JM_FEEDBACK_H

#include "compiler/libcl/libcl.h"
#include "poly/geometry.h"

#define PANLIB_FEEDBACK_BUFFERS 4
#define PANLIB_FEEDBACK_STREAMS 4

/* Words of a vertex that are copied to a buffer */
struct panlib_feedback_output {
   /* In the memory of the vertex, and in the vertex in the buffer */
   uint16_t src_offset_B;
   uint16_t dst_offset_B;

   uint16_t words;
   uint16_t buffer;
};
static_assert(sizeof(struct panlib_feedback_output) == 8,
              "panlib_feedback_output has 2 words");

/* What a draw writes to the transform feedback buffers and adds to the queries.
 * The vertices are those of a geometry shader. A draw without one has the
 * vertices of its last stage, and an input primitive is written as it is.
 */
struct panlib_feedback {
   uint64_t buffers[PANLIB_FEEDBACK_BUFFERS];

   /* In bytes: size of the buffer, distance of the vertices, and the end of the
    * last output in a vertex
    */
   uint32_t sizes[PANLIB_FEEDBACK_BUFFERS];
   uint32_t strides[PANLIB_FEEDBACK_BUFFERS];
   uint32_t output_ends[PANLIB_FEEDBACK_BUFFERS];

   uint32_t buffer_streams[PANLIB_FEEDBACK_BUFFERS];

   /* Mask. Zero if the draw only adds to queries. */
   uint32_t buffers_written;

   /* Vertices of an output primitive */
   uint32_t output_vertices;

   /* Next free byte of each buffer. All draws of a feedback share it. */
   DEVICE(uint32_t) offsets;

   DEVICE(struct panlib_feedback_output) outputs;
   uint32_t nr_outputs;

   /* Output primitives of each input primitive. If counted is set, the count
    * words say it.
    */
   uint32_t prims_per_input;

   /* For each stream: the primitives that are written and the ones that would
    * be written with larger buffers, and the primitives. Zero without a query.
    */
   DEVICE(uint64_t) stream_queries[PANLIB_FEEDBACK_STREAMS];
   DEVICE(uint64_t) prim_queries[PANLIB_FEEDBACK_STREAMS];

   /* Without a geometry shader: the output of the vertex or evaluation shader,
    * and bytes for each vertex
    */
   DEVICE(struct poly_vertex_params) vertices;
   uint32_t vertex_stride_B;

   /* Set by the plan kernel: start of this draw or part in each buffer, and how
    * many primitives of each stream are written
    */
   uint32_t starts_B[PANLIB_FEEDBACK_BUFFERS];
   uint32_t written[PANLIB_FEEDBACK_STREAMS];

   uint32_t counted;
};

#endif
