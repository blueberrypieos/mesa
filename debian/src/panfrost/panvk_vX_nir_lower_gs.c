/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan_core.h>

#include "panvk_macros.h"
#include "panvk_shader.h"

#include "compiler/pan_compiler.h"
#include "compiler/pan_nir.h"
#include "nir_builder.h"
#include "poly/cl/libpoly.h"
#include "poly/nir/poly_nir.h"

#include "jm_geometry.h"

#define load_gs_param(b, field)                                                \
   nir_load_global_constant(                                                   \
      b, 1, 8 * sizeof(((struct panlib_gs_params *)0)->field),                 \
      nir_iadd_imm(b, nir_load_geometry_param_buffer_poly(b),                  \
                   offsetof(struct panlib_gs_params, field)),                  \
      .align_mul = sizeof(((struct panlib_gs_params *)0)->field))

#define LAYER_VIEWPORT_BITS (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)

static void
optimize(nir_shader *nir)
{
   bool progress;

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

/* Shape analysis. It runs on a copy of the shader without outputs. */

static bool
keep_layer_stores(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_LAYER)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
same_value(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;

   return a && b && nir_scalar_is_const(nir_get_scalar(a, 0)) &&
          nir_scalar_is_const(nir_get_scalar(b, 0)) &&
          nir_scalar_as_uint(nir_get_scalar(a, 0)) ==
             nir_scalar_as_uint(nir_get_scalar(b, 0));
}

/* The indices are 8 bits, and 0xff ends a strip */
#define MAX_STATIC_VERTICES 254
#define MAX_STATIC_SLOTS    256

struct static_shape {
   /* Number of the vertex in its strip */
   uint16_t in_strip[MAX_STATIC_SLOTS];
   unsigned slots, count;
   nir_def *layer, *strip_layer;
};

static bool
add_static_instr(nir_intrinsic_instr *intr, struct static_shape *shape)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_output:
      shape->layer = intr->src[0].ssa;
      return true;

   case nir_intrinsic_emit_vertex_with_counter: {
      if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
         return false;

      unsigned slot = nir_src_as_uint(intr->src[0]);
      unsigned in_strip = nir_src_as_uint(intr->src[1]);

      if (slot >= MAX_STATIC_SLOTS)
         return false;

      if (in_strip == 0)
         shape->strip_layer = shape->layer;
      else if (!same_value(shape->strip_layer, shape->layer))
         return false;

      shape->in_strip[slot] = in_strip;
      shape->slots = MAX2(shape->slots, slot + 1);
      return true;
   }

   case nir_intrinsic_set_vertex_and_primitive_count:
      if (!nir_src_is_const(intr->src[0]))
         return false;

      shape->count = nir_src_as_uint(intr->src[0]);
      return true;

   default:
      return true;
   }
}

static bool
is_shape_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_store_output:
   case nir_intrinsic_emit_vertex_with_counter:
   case nir_intrinsic_set_vertex_and_primitive_count:
      return true;
   default:
      return false;
   }
}

/* The strips are known if everything that forms them runs exactly once */
static bool
get_static_shape(const nir_shader *gs, struct static_shape *shape)
{
   nir_shader *nir = nir_shader_clone(NULL, gs);
   bool known = true;

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, keep_layer_stores,
            nir_metadata_control_flow, NULL);
   optimize(nir);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (!is_shape_instr(instr))
            continue;

         known = known && block->cf_node.parent == &impl->cf_node &&
                 add_static_instr(nir_instr_as_intrinsic(instr), shape);
      }
   }

   ralloc_free(nir);
   return known;
}

static bool
set_static_shape(struct panvk_gs_info *info, const struct static_shape *shape)
{
   uint8_t index[PANVK_GS_MAX_STATIC_INDICES] = {0};
   unsigned count = 0;
   bool one_strip = true;

   if (shape->count > MAX_STATIC_VERTICES)
      return false;

   for (unsigned i = 0; i < shape->count; i++) {
      bool restart = i > 0 && shape->in_strip[i] == 0 &&
                     info->output_prim != MESA_PRIM_POINTS;

      if (count + restart >= ARRAY_SIZE(index))
         return false;

      if (restart) {
         index[count++] = 0xff;
         one_strip = false;
      }

      index[count++] = i;
   }

   info->shape = PANVK_GS_SHAPE_STATIC;
   info->slots = shape->slots;
   info->static_vertices = shape->count;

   if (!one_strip) {
      info->static_indices = count;
      memcpy(info->static_index, index, sizeof(index));
   }

   return true;
}

/* Outputs */

struct gs_output {
   nir_variable *vars[4];
   nir_alu_type type;
   uint8_t components;
   bool highp;
};

struct lower_outputs_ctx {
   struct panvk_gs_info *info;
   struct gs_output outputs[VARYING_SLOT_MAX];

   /* Vertices of each stream, if there are streams other than 0 */
   nir_variable *stream_vertices[4];
};

static gl_varying_slot
get_output(const nir_intrinsic_instr *intr)
{
   assert(nir_src_is_const(intr->src[1]) && "no indirect outputs");

   return nir_intrinsic_io_semantics(intr).location +
          nir_src_as_uint(intr->src[1]);
}

static bool
lower_store_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_outputs_ctx *ctx = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   struct gs_output *output = &ctx->outputs[get_output(intr)];
   unsigned component = nir_intrinsic_component(intr);
   nir_alu_type type = nir_intrinsic_src_type(intr);
   nir_def *value = intr->src[0].ssa;

   assert(value->num_components == 1 && "should be scalarized");

   if (value->bit_size == 1) {
      b->cursor = nir_before_instr(&intr->instr);
      value = nir_b2i32(b, value);
      type = nir_type_uint32;
   }

   type = nir_alu_type_get_base_type(type) | value->bit_size;

   if (!output->type)
      output->type = type;
   else if (output->type != type)
      output->type = nir_type_uint | value->bit_size;

   if (!nir_intrinsic_io_semantics(intr).medium_precision)
      output->highp = true;

   if (!output->vars[component]) {
      output->vars[component] = nir_local_variable_create(
         b->impl, glsl_uintN_t_type(value->bit_size), NULL);
      output->components |= BITFIELD_BIT(component);
   }

   assert(glsl_get_bit_size(output->vars[component]->type) == value->bit_size);

   b->cursor = nir_instr_remove(&intr->instr);
   nir_store_var(b, output->vars[component], value, 0x1);
   return true;
}

static nir_def *
load_output_var(nir_builder *b, struct lower_outputs_ctx *ctx,
                gl_varying_slot slot)
{
   nir_variable *var = ctx->outputs[slot].vars[0];

   return var ? nir_u2u32(b, nir_load_var(b, var)) : nir_imm_int(b, 0);
}

/* Primitive of this invocation in the vertex and count buffers */
static nir_def *
load_linear_id(nir_builder *b)
{
   nir_def *id = nir_load_global_invocation_id(b, 32);

   return nir_iadd(b, nir_channel(b, id, 0),
                   nir_imul(b, nir_channel(b, id, 1),
                            load_gs_param(b, prims)));
}

static nir_def *
vertex_address(nir_builder *b, const struct panvk_gs_info *info, nir_def *slot)
{
   unsigned stride_B = 16 * util_bitcount64(info->per_vertex_outputs);

   return nir_iadd(b, load_gs_param(b, vertex_out),
                   nir_imul_imm(b, nir_u2u64(b, slot), stride_B));
}

static unsigned
output_offset(const struct panvk_gs_info *info, gl_varying_slot slot)
{
   return 16 *
          util_bitcount64(info->per_vertex_outputs & BITFIELD64_MASK(slot));
}

static void
store_vertex(nir_builder *b, struct lower_outputs_ctx *ctx, nir_def *slot)
{
   nir_def *addr = vertex_address(b, ctx->info, slot);

   u_foreach_bit64(i, ctx->info->per_vertex_outputs) {
      struct gs_output *output = &ctx->outputs[i];
      nir_def *comps[4];

      u_foreach_bit(c, output->components)
         comps[c] = nir_load_var(b, output->vars[c]);

      unsigned bit_size = nir_alu_type_get_type_size(output->type);
      unsigned mask = output->components;

      while (mask) {
         int start, count;

         /* 16-bit components are 4 bytes apart, as in vertex shader outputs */
         u_bit_scan_consecutive_range(&mask, &start, &count);
         for (int c = start; c < start + count;) {
            unsigned n = bit_size == 32 ? count : 1;

            nir_store_global(
               b, nir_vec(b, &comps[c], n),
               nir_iadd_imm(b, addr, output_offset(ctx->info, i) + 4 * c),
               .align_mul = 16, .align_offset = 4 * c);
            c += n;
         }
      }
   }
}

static void
store_word(nir_builder *b, struct lower_outputs_ctx *ctx, nir_def *slot,
           nir_def *in_strip, unsigned stream)
{
   unsigned vertices = nir_verts_in_output_prim(b->shader);
   nir_def *word = nir_imm_int(b, stream << PANLIB_GS_WORD_STREAM_SHIFT);

   if (vertices == 1) {
      word = nir_ior_imm(b, word, PANLIB_GS_WORD_PRIM);
   } else {
      nir_def *complete = nir_uge_imm(b, in_strip, vertices - 1);

      word = nir_ior(b, word,
                     nir_bcsel(b, complete,
                               nir_imm_int(b, PANLIB_GS_WORD_PRIM),
                               nir_imm_int(b, 0)));
   }

   /* The first triangle ends at vertex 2 of its strip */
   if (vertices == 3) {
      nir_def *odd =
         nir_iand(b, nir_uge_imm(b, in_strip, 3),
                  nir_ine_imm(b, nir_iand_imm(b, in_strip, 1), 0));

      word = nir_ior(b, word,
                     nir_bcsel(b, odd, nir_imm_int(b, PANLIB_GS_WORD_ODD),
                               nir_imm_int(b, 0)));
   }

   if (ctx->info->writes_viewport) {
      nir_def *viewport = load_output_var(b, ctx, VARYING_SLOT_VIEWPORT);

      viewport = nir_umin_imm(b, viewport, PANLIB_GS_MAX_VIEWPORTS);
      word = nir_ior(
         b, word, nir_ishl_imm(b, viewport, PANLIB_GS_WORD_VIEWPORT_SHIFT));
   }

   if (ctx->info->writes_layer) {
      nir_def *layer = load_output_var(b, ctx, VARYING_SLOT_LAYER);

      layer = nir_umin_imm(b, layer, PANLIB_GS_MAX_LAYERS);
      word =
         nir_ior(b, word, nir_ishl_imm(b, layer, PANLIB_GS_WORD_LAYER_SHIFT));
   }

   nir_store_global(b, word,
                    nir_iadd(b, load_gs_param(b, words),
                             nir_ishl_imm(b, nir_u2u64(b, slot), 2)),
                    .align_mul = 4);
}

static void
store_count(nir_builder *b, struct lower_outputs_ctx *ctx, nir_def *slots,
            nir_def *strips)
{
   const struct panvk_gs_info *info = ctx->info;
   unsigned vertices = nir_verts_in_output_prim(b->shader);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *prims[4] = {zero, zero, zero, zero};
   nir_def *words[2];

   if (util_is_power_of_two_nonzero(info->stream_mask)) {
      /* All strips that are left are complete */
      prims[ffs(info->stream_mask) - 1] =
         vertices > 1
            ? nir_isub(b, slots, nir_imul_imm(b, strips, vertices - 1))
            : slots;
   } else {
      u_foreach_bit(i, info->stream_mask)
         prims[i] = nir_load_var(b, ctx->stream_vertices[i]);
   }

   words[0] =
      nir_ior(b, slots, nir_ishl_imm(b, prims[0], PANLIB_GS_COUNT_PRIMS_SHIFT));
   words[1] = nir_ior(
      b, prims[1], nir_ishl_imm(b, prims[2], PANLIB_GS_COUNT_PRIMS2_SHIFT));

   nir_def *offset = nir_imul_imm(b, nir_u2u64(b, load_linear_id(b)),
                                  4 * info->count_words);

   nir_store_global(b, nir_vec(b, words, info->count_words),
                    nir_iadd(b, load_gs_param(b, counts), offset),
                    .align_mul = 4);
}

static bool
lower_emit(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_outputs_ctx *ctx = data;
   bool dynamic = ctx->info->shape == PANVK_GS_SHAPE_DYNAMIC;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter: {
      nir_def *slot =
         nir_iadd(b, nir_imul_imm(b, load_linear_id(b), ctx->info->slots),
                  intr->src[0].ssa);

      store_vertex(b, ctx, slot);
      if (dynamic) {
         unsigned stream = nir_intrinsic_stream_id(intr);
         nir_variable *count = ctx->stream_vertices[stream];

         store_word(b, ctx, slot, intr->src[1].ssa, stream);
         if (count)
            nir_store_var(b, count, nir_iadd_imm(b, nir_load_var(b, count), 1),
                          0x1);
      }
      break;
   }

   case nir_intrinsic_set_vertex_and_primitive_count:
      if (dynamic)
         store_count(b, ctx, intr->src[0].ssa, intr->src[1].ssa);
      break;

   case nir_intrinsic_end_primitive_with_counter:
      break;

   default:
      return false;
   }

   nir_instr_remove(&intr->instr);
   return true;
}

/* Inputs */

struct lower_inputs_ctx {
   /* Index in the vertex buffer of each vertex of the primitive */
   nir_def *vertices[6];
};

static void
load_input_vertices(nir_builder *b, struct lower_inputs_ctx *ctx)
{
   enum mesa_prim prim = b->shader->info.gs.input_primitive;
   unsigned count = mesa_vertices_per_prim(prim);
   nir_def *list = load_gs_param(b, input_indices);
   nir_def *from_list[6], *from_topology[6];

   assert(count <= ARRAY_SIZE(ctx->vertices));

   nir_push_if(b, nir_ine_imm(b, list, 0));
   {
      nir_def *prim =
         nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
      nir_def *first = nir_imul_imm(b, prim, count);

      for (unsigned i = 0; i < count; i++)
         from_list[i] = nir_load_global_constant(
            b, 1, 32,
            nir_iadd_imm(b,
                         nir_iadd(b, list,
                                  nir_ishl_imm(b, nir_u2u64(b, first), 2)),
                         4 * i),
            .align_mul = 4);

      if (count == 3) {
         nir_def *flip = nir_ine_imm(b, load_gs_param(b, flip_winding), 0);
         nir_def *second = from_list[1];

         from_list[1] = nir_bcsel(b, flip, from_list[2], second);
         from_list[2] = nir_bcsel(b, flip, second, from_list[2]);
      }
   }
   nir_push_else(b, NULL);
   {
      nir_def *prims = load_gs_param(b, draw_prims);

      for (unsigned i = 0; i < count; i++)
         from_topology[i] = poly_nir_vertex_id_for_topology_class(
            b, nir_imm_int(b, i), prims, prim);
   }
   nir_pop_if(b, NULL);

   for (unsigned i = 0; i < count; i++)
      ctx->vertices[i] = nir_if_phi(b, from_list[i], from_topology[i]);

   nir_def *first_vertex = load_gs_param(b, first_vertex);
   nir_def *per_instance = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, nir_load_vertex_param_buffer_poly(b),
                   offsetof(struct poly_vertex_params, verts_per_instance)),
      .align_mul = 4);
   nir_def *base = nir_imul(b, nir_load_instance_id(b), per_instance);

   /* Vertex 0 of a triangle fan is first in every part of a draw */
   for (unsigned i = 0; i < count; i++) {
      nir_def *vertex = ctx->vertices[i];
      nir_def *index =
         nir_bcsel(b, nir_ieq_imm(b, vertex, 0), nir_imm_int(b, 0),
                   nir_isub(b, vertex, first_vertex));

      ctx->vertices[i] = nir_iadd(b, index, base);
   }
}

static bool
lower_gs_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_inputs_ctx *ctx = data;

   if (intr->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned count =
      mesa_vertices_per_prim(b->shader->info.gs.input_primitive);
   nir_def *vertex =
      nir_select_from_ssa_def_array(b, ctx->vertices, count, intr->src[0].ssa);

   nir_def_replace(&intr->def, poly_load_per_vertex_input(b, intr, vertex));
   return true;
}

static void
lower_gs_inputs(nir_shader *nir)
{
   struct lower_inputs_ctx ctx;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   load_input_vertices(&b, &ctx);
   nir_progress(true, impl, nir_metadata_none);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_gs_input,
            nir_metadata_control_flow, &ctx);
}

/* Behind tessellation it is the number of the patch */
static nir_def *
load_input_primitive_id(nir_builder *b)
{
   unsigned count = mesa_vertices_per_prim(b->shader->info.gs.input_primitive);
   nir_def *prim = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *tess = load_gs_param(b, tess_params);
   nir_def *patch_id, *draw_id;

   nir_push_if(b, nir_ine_imm(b, tess, 0));
   {
      nir_def *offset =
         nir_imul_imm(b, nir_u2u64(b, prim), count * sizeof(uint32_t));
      nir_def *vertex = nir_load_global_constant(
         b, 1, 32, nir_iadd(b, load_gs_param(b, input_indices), offset),
         .align_mul = 4);

      patch_id = poly_tes_patch_id_dense(b, tess, vertex);
   }
   nir_push_else(b, NULL);
   {
      draw_id = nir_iadd(b, prim, load_gs_param(b, first_prim));
   }
   nir_pop_if(b, NULL);

   return nir_if_phi(b, patch_id, draw_id);
}

static bool
lower_gs_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *value;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_primitive_id:
      value = load_input_primitive_id(b);
      break;
   case nir_intrinsic_load_instance_id:
      value = nir_channel(b, nir_load_global_invocation_id(b, 32), 1);
      break;
   case nir_intrinsic_load_input_topology_poly:
      value = load_gs_param(b, input_topology);
      break;
   case nir_intrinsic_load_provoking_last:
      value = load_gs_param(b, provoking_last);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, value);
   return true;
}

/* The dispatch is rounded up to whole workgroups */
static void
skip_extra_primitives(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;

   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_if *nif =
      nir_push_if(&b, nir_ult(&b, id, load_gs_param(&b, prims)));

   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, nif);
   nir_progress(true, impl, nir_metadata_none);
}

static void
make_compute_shader(nir_shader *nir)
{
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = PANVK_GS_LOCAL_SIZE;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.outputs_written = 0;
   nir->xfb_info = NULL;
}

/* The hardware vertex shader copies the stored vertices */
static nir_shader *
create_rast_shader(const nir_shader *gs, const struct lower_outputs_ctx *ctx)
{
   const struct panvk_gs_info *info = ctx->info;
   uint64_t rast_outputs = info->per_vertex_outputs & ~LAYER_VIEWPORT_BITS;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX,
      pan_get_nir_shader_compiler_options(PAN_ARCH, MESA_SHADER_VERTEX, false),
      "%s_rast", gs->info.name ? gs->info.name : "gs");
   nir_def *vertex = nir_load_vertex_id(&b);
   nir_def *slot, *layer = NULL, *addr;
   bool points = info->output_prim == MESA_PRIM_POINTS;

   /* The hardware needs a position. The shader stays empty if there is none,
    * and nothing is rasterised.
    */
   if (!(rast_outputs & VARYING_BIT_POS)) {
      rast_outputs = 0;
      points = false;
   }

   if (!points)
      rast_outputs &= ~VARYING_BIT_PSIZ;

   b.shader->info.internal = gs->info.internal;

   if (info->shape == PANVK_GS_SHAPE_STATIC) {
      slot = nir_iadd(
         &b, nir_imul_imm(&b, nir_load_instance_id(&b), info->slots), vertex);
   } else {
      nir_def *entry = nir_load_global_constant(
         &b, info->writes_layer ? 2 : 1, 32,
         nir_iadd(&b, load_gs_param(&b, map),
                  nir_imul_imm(&b, nir_u2u64(&b, vertex),
                               sizeof(struct panlib_gs_map_entry))),
         .align_mul = 8);

      slot = nir_channel(&b, entry, 0);
      if (info->writes_layer)
         layer = nir_iand_imm(&b, nir_channel(&b, entry, 1), 0xffff);
   }

   addr = vertex_address(&b, info, slot);

   if (info->shape == PANVK_GS_SHAPE_STATIC && info->writes_layer) {
      layer = nir_load_global_constant(
         &b, 1, 32,
         nir_iadd_imm(&b, addr, output_offset(info, VARYING_SLOT_LAYER)),
         .align_mul = 4);
   }

   u_foreach_bit64(i, rast_outputs) {
      const struct gs_output *output = &ctx->outputs[i];
      unsigned bit_size = nir_alu_type_get_type_size(output->type);
      unsigned mask = i == VARYING_SLOT_POS ? 0xf : output->components;
      unsigned n = util_last_bit(mask);
      nir_def *value;

      if (bit_size == 32) {
         value = nir_load_global_constant(
            &b, n, 32, nir_iadd_imm(&b, addr, output_offset(info, i)),
            .align_mul = 16);
      } else {
         nir_def *comps[4];

         for (unsigned c = 0; c < n; c++)
            comps[c] = nir_load_global_constant(
               &b, 1, bit_size,
               nir_iadd_imm(&b, addr, output_offset(info, i) + 4 * c),
               .align_mul = 4);
         value = nir_vec(&b, comps, n);
      }

      /* The draw is repeated for each layer. Drop the primitives of others. */
      if (i == VARYING_SLOT_POS && layer) {
         nir_def *current = load_sysval(&b, graphics, 32, layer_id);

         value = nir_bcsel(&b, nir_ieq(&b, layer, current), value,
                           nir_imm_vec4(&b, INFINITY, INFINITY, INFINITY, 1.0));
      }

      nir_store_output(&b, value, nir_imm_int(&b, 0),
                       .write_mask = mask,
                       .src_type = output->type,
                       .io_semantics.location =
                          i == VARYING_SLOT_PRIMITIVE_ID
                             ? PANVK_VARYING_SLOT_PATCH_ID
                             : i,
                       .io_semantics.num_slots = 1,
                       .io_semantics.medium_precision = !output->highp);
   }

   if (points && !(rast_outputs & VARYING_BIT_PSIZ))
      nir_store_output(&b, nir_imm_float(&b, 1.0), nir_imm_int(&b, 0),
                       .write_mask = 0x1, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_PSIZ,
                       .io_semantics.num_slots = 1);

   nir_shader *rast = b.shader;

   NIR_PASS(_, rast, pan_nir_lower_vertex_id);
   nir_shader_gather_info(rast, nir_shader_get_entrypoint(rast));
   pan_preprocess_nir(rast, PAN_ARCH);
   NIR_PASS(_, rast, nir_recompute_io_bases, nir_var_shader_out);
   return rast;
}

static bool
gather_outputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   uint64_t *outputs = data;

   if (intr->intrinsic == nir_intrinsic_store_output)
      *outputs |= BITFIELD64_BIT(get_output(intr));

   return false;
}

nir_shader *
panvk_per_arch(nir_lower_gs)(nir_shader *nir, bool force_dynamic,
                             struct panvk_gs_info *info)
{
   struct lower_outputs_ctx ctx = {.info = info};
   uint64_t outputs = 0;

   assert(nir->info.gs.output_primitive == MESA_PRIM_POINTS ||
          util_bitcount(nir->info.gs.active_stream_mask) <= 1);

   unsigned output_vertices = nir_verts_in_output_prim(nir);

   *info = (struct panvk_gs_info){
      .shape = PANVK_GS_SHAPE_DYNAMIC,
      .input_prim = nir->info.gs.input_primitive,
      .output_prim = output_vertices == 3   ? MESA_PRIM_TRIANGLES
                     : output_vertices == 2 ? MESA_PRIM_LINES
                                            : MESA_PRIM_POINTS,
      .stream_mask = MAX2(nir->info.gs.active_stream_mask, 1),
   };
   info->count_words = info->stream_mask > 1 ? 2 : 1;

   NIR_PASS(_, nir, nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out, NULL, NULL);
   nir_shader_intrinsics_pass(nir, gather_outputs, nir_metadata_all, &outputs);

   info->writes_layer = !!(outputs & VARYING_BIT_LAYER);
   info->writes_viewport = !!(outputs & VARYING_BIT_VIEWPORT);

   NIR_PASS(_, nir, poly_nir_lower_gs_invocations);
   lower_gs_inputs(nir);
   NIR_PASS(_, nir, nir_lower_gs_intrinsics,
            nir_lower_gs_intrinsics_count_primitives |
               nir_lower_gs_intrinsics_count_vertices_per_primitive |
               nir_lower_gs_intrinsics_overwrite_incomplete);

   info->slots = nir->info.gs.vertices_out;

   struct static_shape shape = {0};
   bool try_static = !force_dynamic && !info->writes_viewport &&
                     info->stream_mask == 1 && !nir->xfb_info;

   if (try_static && get_static_shape(nir, &shape))
      set_static_shape(info, &shape);

   /* The vertex word holds the layer and the viewport of a dynamic shape */
   info->per_vertex_outputs = outputs;
   if (!nir->xfb_info) {
      if (info->shape == PANVK_GS_SHAPE_DYNAMIC)
         info->per_vertex_outputs &= ~LAYER_VIEWPORT_BITS;
      if (info->output_prim != MESA_PRIM_POINTS)
         info->per_vertex_outputs &= ~VARYING_BIT_PSIZ;
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_store_output,
            nir_metadata_control_flow, &ctx);

   nir_shader *rast = create_rast_shader(nir, &ctx);

   if (!util_is_power_of_two_nonzero(info->stream_mask)) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_before_impl(impl));

      u_foreach_bit(i, info->stream_mask) {
         ctx.stream_vertices[i] =
            nir_local_variable_create(impl, glsl_uint_type(), NULL);
         nir_store_var(&b, ctx.stream_vertices[i], nir_imm_int(&b, 0), 0x1);
      }
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_emit,
            nir_metadata_control_flow, &ctx);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_gs_sysval,
            nir_metadata_none, NULL);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);

   skip_extra_primitives(nir);
   make_compute_shader(nir);
   optimize(nir);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return rast;
}

/* Scale or offset of the viewport that the geometry shader selected for a
 * vertex. The hardware vertex shader calls it after its system values are
 * lowered.
 */
nir_def *
panvk_per_arch(nir_load_gs_viewport)(nir_builder *b, bool offset)
{
   nir_def *params = load_sysval(b, graphics, 64, poly.geometry_params);
   nir_def *vertex =
      nir_iadd(b, nir_load_raw_vertex_id(b),
               load_sysval(b, graphics, 32, vs.raw_vertex_offset));
   nir_def *map = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, params, offsetof(struct panlib_gs_params, map)),
      .align_mul = 8);
   nir_def *entry = nir_iadd(
      b, map,
      nir_imul_imm(b, nir_u2u64(b, vertex),
                   sizeof(struct panlib_gs_map_entry)));
   nir_def *word = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, entry, 4),
                                            .align_mul = 4);
   nir_def *viewports = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, params, offsetof(struct panlib_gs_params, viewports)),
      .align_mul = 8);
   nir_def *addr =
      nir_iadd(b, viewports,
               nir_imul_imm(b, nir_u2u64(b, nir_ushr_imm(b, word, 16)),
                            sizeof(struct panlib_gs_viewport)));

   return nir_load_global_constant(
      b, 3, 32,
      nir_iadd_imm(b, addr,
                   offset ? offsetof(struct panlib_gs_viewport, offset)
                          : offsetof(struct panlib_gs_viewport, scale)),
      .align_mul = 16);
}
