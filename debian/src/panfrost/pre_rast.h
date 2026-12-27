/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_PRE_RAST_H
#define PANLIB_PRE_RAST_H

#include "compiler/libcl/libcl.h"
#include "poly/geometry.h"

/* pass_more after a pass that had no memory for the next primitive */
#define PANLIB_PASS_STUCK 2

/* The common part of a draw with tessellation or geometry shaders that is done
 * in parts. The jobs of a part are in two batches. The first one runs the
 * shaders and counts what the draw will need. The second one is submitted once
 * for each pass. This is the first member of the loop state of such a draw.
 */
struct panlib_part_loop {
   /* Memory of a pass. The driver sets it before the first pass of a part. */
   struct poly_heap heap;

   /* Set by the driver: the largest size of a pass */
   uint32_t max_heap_B;

   /* Read by the driver after the first batch: whether there are more parts,
    * the number of passes, and the heap size and index count of the largest one
    */
   uint32_t more;
   uint32_t passes;
   uint32_t pass_B;
   uint32_t pass_indices;

   /* The least memory that every pass can do with. With less than pass_B there
    * are more passes, and pass_more says after each one whether another
    * follows.
    */
   uint32_t pass_min_B;
   uint32_t pass_more;

   /* Set by the driver: the number of passes is not known, so that pass_more
    * always decides
    */
   uint32_t open_passes;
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
