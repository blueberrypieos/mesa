/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_PRE_RAST_H
#define PANVK_CMD_PRE_RAST_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include "panvk_cmd_desc_state.h"
#include "panvk_mempool.h"
#include "panvk_shader.h"

#include "compiler/shader_enums.h"
#include "poly/geometry.h"

struct panlib_gs_job;
struct panlib_gs_targets;
struct panlib_gs_view_jobs;
struct panlib_tess_targets;
struct panvk_batch;
struct panvk_cmd_buffer;
struct panvk_device;
struct panvk_pre_rast_draw;

/* A job chain has 500 ms. The limits below aim at a fifth of that. They are for
 * one shader core and for shaders of up to PANVK_SMALL_SHADER_CYCLES.
 */
#define PANVK_PASS_VERTICES       150000
#define PANVK_PART_INVOCATIONS    300000
#define PANVK_SMALL_SHADER_CYCLES 64

/* Size of the heap */
#define PANVK_PRE_RAST_HEAP_B (4 << 20)

/* The most memory for a pass of the tessellator before a geometry shader. One
 * patch always fits.
 */
#define PANVK_TESS_GS_PASS_B (16 << 20)

/* Room for the alignment of the allocations of a draw */
#define PANVK_PRE_RAST_EXTRA_B 256

#define PANVK_JOB_ERROR UINT_MAX

/* The draw command of the application */
struct panvk_api_draw {
   uint32_t vertex_count;
   uint32_t instance_count;

   /* Zero for a non-indexed draw */
   uint32_t index_size;
   uint32_t first_index;

   int32_t first_vertex;
   uint32_t first_instance;

   /* Address of the draw command of an indirect draw, else zero. The counts and
    * first_index are then unused.
    */
   uint64_t indirect_cmd;
};

typedef VkResult (*panvk_pre_rast_prepare_descs)(
   struct panvk_cmd_buffer *cmdbuf, struct panvk_pre_rast_draw *draw);

/* Add the jobs before the draw. Returns the ID of the last one, or zero on
 * failure. It is also zero without any job, for a draw that rasterises nothing.
 */
typedef unsigned (*panvk_pre_rast_launch)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_pre_rast_draw *draw,
   uint64_t vs_attribs, uint64_t vs_attrib_bufs,
   const struct pan_ptr *vs_copy_desc, const struct pan_ptr *fs_copy_desc,
   uint32_t layer_count);

/* The common part of a draw whose vertices come from compute shaders. The first
 * member of the draw of each kind.
 */
struct panvk_pre_rast_draw {
   struct panvk_api_draw api;

   /* Set by the function that starts the draw */
   panvk_pre_rast_prepare_descs prepare_descs;
   panvk_pre_rast_launch launch;

   /* Jobs that launch() adds at most */
   uint32_t max_jobs;

   /* The shaders run only for their stores */
   bool no_raster;

   /* What is rasterised */
   enum mesa_prim prim;
   bool flip_front_face;

   /* Command of an indexed draw, and its index range. Zero for a draw with the
    * counts below. The stride is not zero if each layer has its own command.
    */
   uint64_t draw_cmd;
   uint64_t index_range;
   uint32_t draw_cmd_stride;

   /* 32-bit indices, or 8-bit indices with restarts */
   uint32_t index_size;
   uint64_t index_buffer;

   /* Vertices and instances, and the number of indices or zero. The most that
    * there can be if the draw has a list of jobs.
    */
   uint32_t vertex_count;
   uint32_t instance_count;
   uint32_t index_count;

   /* The jobs of the draw go to this list, for the kernel that sets their size
    */
   struct panlib_gs_job *jobs;
   uint32_t nr_jobs;

   /* A draw to several viewports has a list of tiler jobs for each layer, and
    * the state of the viewports. Zero for any other draw.
    */
   struct panlib_gs_view_jobs *view_jobs;
   uint64_t view_jobs_gpu;
   uint64_t views;

   /* Next free heap memory for the varyings of a layer. Zero if they are
    * allocated in another way.
    */
   uint64_t varyings;

   uint64_t vertex_params;

   /* What a small draw can use of the heap and of the tiler heap */
   uint64_t heap_B;
   uint64_t tiler_B;

   /* Address of the 'struct poly_heap' for the varyings */
   uint64_t heap;

   /* The state of a draw that is done in parts. It starts with
    * 'struct panlib_part_loop'.
    */
   struct panvk_priv_mem loop;
};

/* What a draw captures and counts. params is zero for nothing. */
struct panvk_feedback_draw {
   uint64_t params;
   bool copy;
};

struct panvk_tess_draw {
   struct panvk_pre_rast_draw base;

   uint32_t patches;
   uint64_t tess_params;
   uint64_t targets;
   struct panlib_tess_targets *targets_cpu;

   struct pan_ptr tcs_copy_desc;
   struct pan_ptr tes_copy_desc;

   /* Before a geometry shader: its vertex parameters, and whether it must swap
    * vertices of a triangle
    */
   uint64_t tes_params;
   bool flip_winding;

   /* Add the primitives to an active query */
   bool count_prims;
};

struct panvk_gs_draw {
   struct panvk_pre_rast_draw base;

   /* Input primitives of an instance */
   uint32_t prims;
   uint64_t gs_params;

   /* The tessellated draw in front, or NULL */
   struct panvk_tess_draw *tess;

   /* Address of the 'struct poly_heap' for the parts */
   uint64_t part_heap;

   /* There is no geometry shader. The draw only captures the output of the last
    * stage, or only counts its primitives.
    */
   bool capture;
   bool count_only;

   struct panvk_feedback_draw feedback;
   struct panlib_gs_views *views_cpu;

   /* The jobs of a small draw with variable output */
   uint64_t jobs;

   /* Draw in parts */
   uint64_t targets;
   struct panlib_gs_targets *targets_cpu;

   struct pan_ptr gs_copy_desc;
};

/* Allocate and fill the parameters. The shaders must be linked. Returns false
 * for nothing to draw. A small draw gets its range of the heap, which can close
 * the batch.
 */
bool panvk_per_arch(cmd_init_tess_draw)(struct panvk_cmd_buffer *cmdbuf,
                                        struct panvk_tess_draw *draw,
                                        uint32_t layer_count, bool before_gs);
bool panvk_per_arch(cmd_init_gs_draw)(struct panvk_cmd_buffer *cmdbuf,
                                      struct panvk_gs_draw *draw,
                                      uint32_t layer_count);

/* Add the batches of a tessellated draw before the first batch of the geometry
 * shader. The first one has all descriptor copies. Returns false on failure.
 */
bool panvk_per_arch(cmd_launch_tess_before_gs)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_tess_draw *draw,
   uint64_t vs_attribs, uint64_t vs_attrib_bufs,
   const struct pan_ptr *vs_copy_desc, const struct pan_ptr *gs_copy_desc,
   const struct pan_ptr *fs_copy_desc);

/* Create the heap with the first draw that needs it, and the one of geometry
 * shaders behind tessellation
 */
bool panvk_per_arch(init_pre_rast_heap)(struct panvk_device *dev, bool tess_gs);

/* Get a range of the heap for a draw of the current batch. The batch is closed
 * if it has no room for the range or for the jobs of the draw. Returns the
 * address of the range, aligned to 64 bytes.
 */
uint64_t panvk_per_arch(cmd_alloc_pre_rast_heap)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_pre_rast_draw *draw);

/* Job IDs that a draw takes at most */
uint32_t panvk_per_arch(pre_rast_job_count)(
   const struct panvk_pre_rast_draw *draw, uint32_t layer_count);

/* What the indirect draw helper allocates for the varyings of a draw */
void panvk_per_arch(cmd_pre_rast_varying_size)(
   const struct panvk_cmd_buffer *cmdbuf, uint32_t layer_count,
   uint32_t *stride_B, uint32_t *extra_B);

/* Command buffer memory for shader output. Returns zero on failure. */
uint64_t panvk_per_arch(cmd_alloc_pre_rast_output)(
   struct panvk_cmd_buffer *cmdbuf, uint64_t size);

/* Cost of a shader invocation, 1 for a small shader */
uint32_t panvk_per_arch(shader_cost)(const struct panvk_shader_variant *shader);

uint32_t panvk_per_arch(core_count)(const struct panvk_device *dev);

/* The parameters of the software vertex shader for a draw of api->vertex_count
 * vertices from the first one
 */
void panvk_per_arch(cmd_fill_sw_vs_params)(
   const struct panvk_cmd_buffer *cmdbuf, const struct panvk_api_draw *api,
   uint64_t output_buffer, struct panvk_sw_vs_params *params);

/* Allocate the loop state of a draw that is done in parts, and copy it. The
 * command of a direct draw goes to memory for the setup kernel.
 */
bool panvk_per_arch(cmd_alloc_part_loop)(struct panvk_cmd_buffer *cmdbuf,
                                         struct panvk_pre_rast_draw *draw,
                                         const void *loop, size_t size);

/* Open a batch for the jobs of a part, before the current one. That one has the
 * draw, which is submitted for each pass, if has_draw is set. Returns false on
 * failure, else cmd_end_part_batch() goes back to that one.
 */
bool panvk_per_arch(cmd_begin_part_batch)(struct panvk_cmd_buffer *cmdbuf,
                                          struct panvk_priv_mem loop,
                                          bool has_draw);

/* Close a batch that waits for events. A batch in front of a draw comes after
 * these waits then.
 */
void panvk_per_arch(cmd_flush_events)(struct panvk_cmd_buffer *cmdbuf);

/* The same without a loop, for the jobs of a pass of the tessellator */
bool panvk_per_arch(cmd_begin_pass_batch)(struct panvk_cmd_buffer *cmdbuf);
void panvk_per_arch(cmd_end_part_batch)(struct panvk_cmd_buffer *cmdbuf,
                                        struct panvk_batch *draw_batch);

VkResult panvk_per_arch(cmd_prepare_pre_rast_descs)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_desc_info *info,
   struct panvk_shader_desc_state *state, struct pan_ptr *copy_desc);

unsigned panvk_per_arch(cmd_add_copy_desc_job)(struct panvk_batch *batch,
                                               const struct pan_ptr *job);

/* Where the captured vertices and primitives come from */
struct panvk_feedback_source {
   const struct panvk_feedback_info *info;

   /* Vertices of an output primitive, and output primitives of an input
    * primitive unless the shader counts them
    */
   uint32_t output_vertices;
   uint32_t prims_per_input;
   bool counted;

   /* Without a geometry shader: address of the 'struct poly_vertex_params' */
   uint64_t vertices;
   uint32_t vertex_stride_B;

   /* Whether the draw adds to the queries for generated primitives */
   bool count_prims;
};

/* Allocate and fill the parameters. Returns false on failure. */
bool panvk_per_arch(cmd_init_feedback)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_feedback_source *source,
   struct panvk_feedback_draw *draw);

/* Add the jobs after the last stage. If patched is set, a kernel sets the size
 * of the copy job. Returns the address of that job, or zero without one.
 */
uint64_t panvk_per_arch(cmd_add_feedback)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_feedback_draw *draw,
   uint64_t gs_params, uint32_t prims, bool patched, unsigned dep);

/* Add the primitives of the tessellator to the active query */
void panvk_per_arch(cmd_count_tess_prims)(struct panvk_cmd_buffer *cmdbuf,
                                          uint64_t tess_params,
                                          uint32_t prim_vertices, unsigned dep);

/* Add what the CPU has counted to the active query */
void panvk_per_arch(cmd_add_direct_prims)(struct panvk_cmd_buffer *cmdbuf);

/* The list that a draw with an adjacency topology becomes without a geometry
 * shader
 */
struct panvk_adjacency_list {
   /* The draw is done in parts and is the only one of its batch */
   bool parts;

   uint64_t draw_cmd;
   uint64_t index_buffer;
   uint64_t index_buffer_B;
};

/* Add a batch before the current one that writes the list, in as many parts as
 * it needs. The list of an indirect draw has a fixed size, so it can take
 * several draws, each one with all instances. The current batch must be empty
 * then. Returns false on failure.
 */
bool panvk_per_arch(cmd_unroll_adjacency)(struct panvk_cmd_buffer *cmdbuf,
                                          const struct panvk_api_draw *api,
                                          struct panvk_adjacency_list *list);

/* A draw with the command at an address */
void panvk_per_arch(cmd_draw_indirect_address)(struct panvk_cmd_buffer *cmdbuf,
                                               uint64_t cmd);

/* A shader stage that runs as a compute job */
struct panvk_stage_dispatch {
   const struct panvk_shader_variant *shader;
   const struct panvk_shader_desc_state *desc;
   uint64_t attributes;
   uint64_t attribute_bufs;
   uint32_t count_x, count_y;
   unsigned dep1, dep2;

   /* A kernel sets the size of the job */
   bool patched;

   /* Set by cmd_dispatch_stage(), zero for an empty shader */
   uint64_t job;
   uint64_t push_uniforms;
};

/* Returns the ID of the job, dep1 for an empty shader, or PANVK_JOB_ERROR */
unsigned panvk_per_arch(cmd_dispatch_stage)(
   struct panvk_cmd_buffer *cmdbuf, struct panvk_stage_dispatch *dispatch);

/* Addresses of the IDs in the push uniforms of a software vertex shader, for
 * the setup kernel. Zero for an ID that the shader does not use.
 */
void panvk_per_arch(sw_vs_id_addresses)(
   const struct panvk_stage_dispatch *dispatch, uint64_t *first_vertex,
   uint64_t *base_instance);

#endif
