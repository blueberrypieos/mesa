/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_TESSELLATION_H
#define PANLIB_TESSELLATION_H

/* An output that the evaluation shader does not write is read from the next
 * slot
 */
#define PANLIB_TESS_TES_EXTRA_B 16

#include "compiler/libcl/libcl.h"
#include "poly/geometry.h"
#include "pre_rast.h"

/* A tessellated draw that is done in parts */
struct panlib_tess_loop {
   struct panlib_part_loop part;

   /* Set by the driver: limits of a part and of a pass, and what a pass
    * allocates from the heap for each vertex and on top of that
    */
   uint32_t max_patches;
   uint32_t max_vertices;
   uint32_t varying_stride_B;
   uint32_t varying_extra_B;

   /* Set by the driver: layers of the draw, and how many of them a pass has.
    * With fewer than all, each layer has its own draw command.
    */
   uint32_t layers;
   uint32_t pass_layers;

   /* Start of the next part. Zero before the first one. */
   uint32_t next_patch;
   uint32_t next_instance;

   /* Patches of the current pass */
   uint32_t pass_first;
   uint32_t pass_end;

   /* First layer of the next pass, for the same patches unless it is zero */
   uint32_t pass_layer;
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
   DEVICE(uint8_t) tes_job;

   /* Vertex parameters of an evaluation shader that runs before a geometry
    * shader. Its output is what a pass allocates for each vertex.
    */
   DEVICE(struct panlib_sw_vs_params) tes_params;

   /* Push uniforms of the vertex shader */
   DEVICE(uint32_t) first_vertex;
   DEVICE(uint32_t) base_instance;
};

#endif
