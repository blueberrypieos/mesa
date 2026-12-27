/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * Copyright © 2021-2026 Collabora Ltd.
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan_core.h>

#include "panvk_macros.h"
#include "panvk_shader.h"

#include "nir_builder.h"
#include "pan_nir.h"
#include "poly/cl/libpoly.h"
#include "poly/geometry.h"
#include "poly/nir/poly_nir.h"
#include "poly/tessellator.h"

static void
make_compute_shader(nir_shader *nir, unsigned local_size)
{
   NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_view_index, 0);
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = local_size;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->xfb_info = NULL;
}

static nir_def *
load_vertex_param(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, nir_load_vertex_param_buffer_poly(b), offset),
      .align_mul = 4);
}

/* Element of a vertex buffer for one attribute, from the step table that
 * follows the vertex params
 */
static nir_def *
attribute_element(nir_builder *b, unsigned attrib)
{
   nir_def *step = load_vertex_param(
      b, offsetof(struct panvk_sw_vs_params, steps[attrib]));
   nir_def *per_instance, *per_vertex;

   nir_def *mask =
      load_vertex_param(b, offsetof(struct panvk_sw_vs_params, instance_mask));
   nir_push_if(b, nir_test_mask(b, mask, BITFIELD_BIT(attrib)));
   {
      nir_def *index = nir_udiv(b, nir_load_instance_id(b),
                                nir_umax_imm(b, step, 1));
      index = nir_bcsel(b, nir_ieq_imm(b, step, 0), nir_imm_int(b, 0), index);
      per_instance = nir_iadd(b, index, nir_load_base_instance(b));
   }
   nir_push_else(b, NULL);
   {
      per_vertex = nir_load_raw_vertex_id(b);
   }
   nir_pop_if(b, NULL);

   return nir_if_phi(b, per_instance, per_vertex);
}

struct lower_inputs_ctx {
   nir_def *elements[MAX_VS_ATTRIBS];
};

static bool
gather_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   uint32_t *attribs = data;

   if (intr->intrinsic == nir_intrinsic_load_input) {
      assert(nir_src_is_const(intr->src[0]));
      *attribs |=
         BITFIELD_BIT(nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]));
   }

   return false;
}

static bool
lower_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct lower_inputs_ctx *ctx = data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   unsigned attrib = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
   unsigned component = nir_intrinsic_component(intr);
   nir_alu_type type = nir_intrinsic_dest_type(intr);

   if (type == nir_type_uint32 || type == nir_type_int32)
      type = 32;

   nir_def *value = nir_load_attr_pan(
      b, intr->num_components + component, intr->def.bit_size,
      ctx->elements[attrib], nir_imm_int(b, 0), nir_imm_int(b, attrib),
      .dest_type = type, .io_semantics = nir_intrinsic_io_semantics(intr));

   nir_def_replace(&intr->def, nir_shift_channels(b, value, -(int)component,
                                                  intr->num_components));
   return true;
}

/* Add the first vertex and instance of this part of the draw to the IDs that
 * the shader reads. Must run before the output stores are lowered, which use
 * the ID within the part.
 */
static bool
offset_sw_vs_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned offset;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_raw_vertex_id:
      offset = offsetof(struct panvk_sw_vs_params, first_vertex);
      break;
   case nir_intrinsic_load_instance_id:
      offset = offsetof(struct panvk_sw_vs_params, first_instance);
      break;
   default:
      return false;
   }

   b->cursor = nir_after_instr(&intr->instr);

   nir_def *id = nir_iadd(b, &intr->def, load_vertex_param(b, offset));

   nir_def_rewrite_uses_after(&intr->def, id);
   return true;
}

static bool
lower_sw_vs_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *id;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_raw_vertex_offset:
      id = nir_imm_int(b, 0);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
      break;
   case nir_intrinsic_load_instance_id:
      id = nir_channel(b, nir_load_global_invocation_id(b, 32), 1);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, id);
   return true;
}

/* The dispatch is rounded up to whole workgroups */
static void
skip_extra_vertices(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *count =
      poly_input_vertices(&b, nir_load_vertex_param_buffer_poly(&b));
   nir_def *used = nir_ult(&b, id, count);
   nir_cf_list body;

   nir_cf_extract(&body, b.cursor, nir_after_impl(impl));
   b.cursor = nir_after_impl(impl);

   nir_if *nif = nir_push_if(&b, used);

   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, nif);
   nir_progress(true, impl, nir_metadata_none);
}

uint32_t
panvk_per_arch(nir_lower_sw_vs)(nir_shader *nir, struct panvk_tess_info *info)
{
   struct lower_inputs_ctx ctx = {0};
   uint32_t attribs = 0;

   info->per_vertex_outputs = nir->info.outputs_written;

   nir_shader_intrinsics_pass(nir, gather_input, nir_metadata_all, &attribs);

   nir_builder b =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   u_foreach_bit(i, attribs)
      ctx.elements[i] = attribute_element(&b, i);

   if (attribs)
      nir_progress(true, b.impl, nir_metadata_none);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_input,
            nir_metadata_control_flow, &ctx);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, offset_sw_vs_id,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sw_vs_id,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, poly_nir_lower_sw_vs);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);

   skip_extra_vertices(nir);
   make_compute_shader(nir, PANVK_SW_VS_LOCAL_SIZE);

   return util_last_bit(attribs);
}

/* Outputs are in global memory after poly_nir_lower_tcs(), and a patch does not
 * always fit in one subgroup. The primitive ID starts at the first patch of
 * this part of the draw.
 */
static bool
lower_tcs_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_primitive_id) {
      b->cursor = nir_before_instr(&intr->instr);

      nir_def *first = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, nir_load_tess_param_buffer_poly(b),
                      offsetof(struct poly_tess_params, first_patch)),
         .align_mul = 4);

      nir_def_replace(
         &intr->def,
         nir_iadd(b, nir_channel(b, nir_load_workgroup_id(b), 0), first));
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   nir_variable_mode modes = nir_intrinsic_memory_modes(intr);

   if (!(modes & nir_var_shader_out))
      return false;

   nir_intrinsic_set_memory_modes(
      intr, (modes & ~nir_var_shader_out) | nir_var_mem_global);
   return true;
}

/* Both tessellation stages can hold the modes */
static void
get_modes(const nir_shader *nir, struct panvk_tess_info *info)
{
   info->mode = nir->info.tess._primitive_mode;
   info->spacing = nir->info.tess.spacing;
   info->ccw = nir->info.tess.ccw;
   info->points = nir->info.tess.point_mode;
}

void
panvk_per_arch(nir_lower_tcs)(nir_shader *nir, struct panvk_tess_info *info)
{
   get_modes(nir, info);
   info->per_vertex_outputs = poly_tcs_per_vertex_outputs(nir);
   info->tcs_stride_B = poly_tcs_output_stride(nir);
   info->tcs_vertices_out = nir->info.tess.tcs_vertices_out;
   info->tcs_patch_outputs = util_last_bit(nir->info.patch_outputs_written);

   NIR_PASS(_, nir, nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_tcs_intr,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, poly_nir_lower_tcs, false);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);

   make_compute_shader(nir, info->tcs_vertices_out);
}

/* Pass the patch number on. Must run before panvk_per_arch(nir_lower_tes)(). */
void
panvk_per_arch(nir_write_patch_id)(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));

   nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                    .src_type = nir_type_uint32,
                    .io_semantics = {
                       .location = PANVK_VARYING_SLOT_PATCH_ID,
                       .num_slots = 1,
                    });
   nir_progress(true, impl, nir_metadata_control_flow);
}

static bool
lower_fs_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool *linked = data;

   if (intr->intrinsic != nir_intrinsic_load_primitive_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);

   nir_def *id = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                .dest_type = nir_type_uint32,
                                .io_semantics = {
                                   .location = PANVK_VARYING_SLOT_PATCH_ID,
                                   .num_slots = 1,
                                });

   if (!*linked) {
      nir_def *has_patch_id = load_sysval(b, graphics, 32, has_patch_id);

      id = nir_bcsel(b, nir_ine_imm(b, has_patch_id, 0), id, &intr->def);
   }

   nir_def_rewrite_uses_after(&intr->def, id);
   return true;
}

/* The hardware counts the triangles of each job. Behind a tessellator the
 * primitive ID is the patch number. Without a linked vertex stage the draw
 * decides which one to use.
 */
void
panvk_per_arch(nir_lower_fs_primitive_id)(
   nir_shader *nir, const struct pan_varying_layout *vs_varying_layout)
{
   bool linked = vs_varying_layout != NULL;

   if (linked && !pan_varying_layout_find_slot(vs_varying_layout,
                                               PANVK_VARYING_SLOT_PATCH_ID))
      return;

   bool progress = false;

   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_fs_primitive_id,
            nir_metadata_control_flow, &linked);
   if (progress)
      NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
}

static bool
lower_dynamic_tess_coord(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_tess_coord)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *addr = nir_iadd_imm(b, nir_load_tess_param_buffer_poly(b),
                                offsetof(struct poly_tess_params, triangles));
   nir_def *triangles = nir_load_global_constant(b, 1, 32, addr, .align_mul = 4);
   nir_def *xy = nir_load_tess_coord_xy(b);
   nir_def *x = nir_channel(b, xy, 0);
   nir_def *y = nir_channel(b, xy, 1);
   nir_def *z = nir_fsub(b, nir_fsub_imm(b, 1.0f, y), x);

   z = nir_bcsel(b, nir_ine_imm(b, triangles, 0), z, nir_imm_float(b, 0.0f));
   nir_def_replace(&intr->def, nir_vec3(b, x, y, z));
   return true;
}

void
panvk_per_arch(nir_lower_tes)(nir_shader *nir, struct panvk_tess_info *info)
{
   get_modes(nir, info);

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);
   if (!info->mode)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_dynamic_tess_coord,
               nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, poly_nir_lower_tes_dense, true);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, pan_nir_lower_vertex_id);
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_out);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* Invocation x runs a vertex of the current pass. The tessellator numbers the
 * vertices over all passes.
 */
static bool
lower_sw_tes_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *id;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      id = nir_iadd(
         b, nir_channel(b, nir_load_global_invocation_id(b, 32), 0),
         load_vertex_param(b,
                           offsetof(struct panvk_sw_vs_params, first_vertex)));
      break;
   case nir_intrinsic_load_instance_id:
      id = nir_imm_int(b, 0);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, id);
   return true;
}

void
panvk_per_arch(nir_lower_sw_tes)(nir_shader *nir, struct panvk_tess_info *info)
{
   get_modes(nir, info);

   NIR_PASS(_, nir, nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out, NULL, NULL);
   if (!info->mode)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_dynamic_tess_coord,
               nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, poly_nir_lower_tes_dense, true);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   info->per_vertex_outputs = nir->info.outputs_written;

   NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sw_tes_id,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);
   NIR_PASS(_, nir, nir_opt_cse);

   skip_extra_vertices(nir);
   make_compute_shader(nir, PANVK_SW_VS_LOCAL_SIZE);
}
