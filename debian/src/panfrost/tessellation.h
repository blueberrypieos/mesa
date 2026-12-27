/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_TESSELLATION_H
#define PANLIB_TESSELLATION_H

#include "compiler/libcl/libcl.h"
#include "poly/geometry.h"

/* A tessellated draw that is done in parts. The jobs of a part are in two
 * batches. The first one runs the vertex and control shaders and counts what the
 * tessellator will write. The second one is submitted once for each pass.
 */
struct panlib_tess_loop {
   /* Set by the driver: limits of a part and of a pass, and what a pass
    * allocates from the heap for each vertex and on top of that
    */
   uint32_t max_patches;
   uint32_t max_vertices;
   uint32_t max_heap_B;
   uint32_t varying_stride_B;
   uint32_t varying_extra_B;

   /* Memory of a pass. The driver sets it before the first pass of a part. */
   struct poly_heap heap;

   /* Start of the next part. Zero before the first one. */
   uint32_t next_patch;
   uint32_t next_instance;

   /* Read by the driver after the first batch: whether there are more parts, the
    * number of passes, and the heap size and index count of the largest one
    */
   uint32_t more;
   uint32_t passes;
   uint32_t pass_B;
   uint32_t pass_indices;
   uint32_t patch_B;
   uint32_t nr_patches;

   /* Patches of the current pass */
   uint32_t pass_first;
   uint32_t pass_end;
};

/* What the kernels of a draw that is done in parts write to besides the
 * parameters. An address is zero if there is nothing to write.
 */
struct panlib_tess_targets {
   /* Compute jobs */
   DEVICE(uint8_t) vs_job;
   DEVICE(uint8_t) tcs_job;
   DEVICE(uint8_t) count_job;
   DEVICE(uint8_t) emit_job;

   /* Push uniforms of the vertex shader */
   DEVICE(uint32_t) first_vertex;
   DEVICE(uint32_t) base_instance;
};

/* What load_vertex_param_buffer_poly points to on Bifrost. The attribute steps
 * follow.
 */
struct panlib_sw_vs_params {
   struct poly_vertex_params poly;

   /* Vertex and instance of the draw that invocation 0 runs */
   uint32_t first_vertex;
   uint32_t first_instance;
};

#endif
