/*
 * Copyright © 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/v3d_compiler.h"
#include "compiler/nir/nir_builder.h"

struct gs_walk {
        nir_def *viewport;
        nir_def *layer;
        nir_def *strip;
        bool strip_open;
        bool strip_mixed;
        bool changes_in_strip;
        bool layer_is_viewport;
};

static bool
same_value(nir_def *a, nir_def *b)
{
        if (a == b)
                return true;
        if (!a || !b)
                return false;
        nir_scalar sa = nir_scalar_resolved(a, 0);
        nir_scalar sb = nir_scalar_resolved(b, 0);
        if (nir_scalar_is_const(sa) && nir_scalar_is_const(sb))
                return nir_scalar_as_uint(sa) == nir_scalar_as_uint(sb);
        return nir_scalar_equal(sa, sb);
}

static void
walk_block(struct gs_walk *w, nir_block *block)
{
        nir_foreach_instr(instr, block) {
                if (instr->type == nir_instr_type_jump && w->strip_open)
                        w->changes_in_strip = true;
                if (instr->type != nir_instr_type_intrinsic)
                        continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                case nir_intrinsic_store_output: {
                        unsigned slot = nir_intrinsic_io_semantics(intr).location;
                        if (slot == VARYING_SLOT_VIEWPORT)
                                w->viewport = intr->src[0].ssa;
                        else if (slot == VARYING_SLOT_LAYER)
                                w->layer = intr->src[0].ssa;
                        break;
                }
                case nir_intrinsic_emit_vertex:
                        if (!w->viewport || !same_value(w->viewport, w->layer))
                                w->layer_is_viewport = false;
                        if (!w->strip_open) {
                                w->strip = w->viewport;
                                w->strip_open = true;
                                w->strip_mixed = false;
                        }
                        if (w->strip_mixed || !w->strip ||
                            !same_value(w->strip, w->viewport))
                                w->changes_in_strip = true;
                        break;
                case nir_intrinsic_end_primitive:
                        w->strip_open = false;
                        w->strip_mixed = false;
                        break;
                default:
                        break;
                }
        }
}

static void
walk_merge(struct gs_walk *w, const struct gs_walk *other)
{
        w->changes_in_strip |= other->changes_in_strip;
        w->layer_is_viewport &= other->layer_is_viewport;
        if (w->viewport != other->viewport)
                w->viewport = NULL;
        if (w->layer != other->layer)
                w->layer = NULL;
        if (!other->strip_open)
                return;
        if (!w->strip_open) {
                w->strip = other->strip;
                w->strip_mixed = other->strip_mixed;
                w->strip_open = true;
        } else if (w->strip != other->strip) {
                w->strip_mixed = true;
        } else {
                w->strip_mixed |= other->strip_mixed;
        }
}

static bool
def_in_loop(nir_def *def, nir_loop *loop)
{
        for (nir_cf_node *n = &nir_def_block(def)->cf_node; n; n = n->parent) {
                if (n == &loop->cf_node)
                        return true;
        }
        return false;
}

static void
walk_cf_list(struct gs_walk *w, struct exec_list *list)
{
        foreach_list_typed(nir_cf_node, node, node, list) {
                switch (node->type) {
                case nir_cf_node_block:
                        walk_block(w, nir_cf_node_as_block(node));
                        break;
                case nir_cf_node_if: {
                        nir_if *nif = nir_cf_node_as_if(node);
                        struct gs_walk other = *w;
                        walk_cf_list(w, &nif->then_list);
                        walk_cf_list(&other, &nif->else_list);
                        walk_merge(w, &other);
                        break;
                }
                case nir_cf_node_loop: {
                        nir_loop *loop = nir_cf_node_as_loop(node);
                        w->viewport = NULL;
                        w->layer = NULL;
                        for (int i = 0; i < 2; i++) {
                                struct gs_walk before = *w;
                                walk_cf_list(w, &loop->body);
                                if (nir_loop_has_continue_construct(loop)) {
                                        w->viewport = NULL;
                                        w->layer = NULL;
                                        walk_cf_list(w, &loop->continue_list);
                                }
                                if (w->strip_open && w->strip &&
                                    def_in_loop(w->strip, loop))
                                        w->strip_mixed = true;
                                walk_merge(w, &before);
                        }
                        break;
                }
                default:
                        w->changes_in_strip = true;
                        w->layer_is_viewport = false;
                        break;
                }
        }
}

#define MAX_CHANNELS (4 * V3D_MAX_FS_INPUTS)

struct split_channel {
        nir_io_semantics sem;
        nir_alu_type type;
        unsigned base;
        unsigned component;
        nir_variable *var[3];
};

struct split_state {
        struct split_channel channels[MAX_CHANNELS];
        unsigned num_channels;
        nir_variable *count;
        nir_variable *primitive_index;
        unsigned primitives_per_invocation;
        unsigned prim_vertices;
        bool provoking_last;
};

static struct split_channel *
get_channel(struct split_state *state, nir_function_impl *impl,
            nir_intrinsic_instr *intr)
{
        nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
        unsigned offset = nir_src_as_uint(*nir_get_io_offset_src(intr));
        unsigned base = nir_intrinsic_base(intr) + offset;
        unsigned component = nir_intrinsic_component(intr);
        sem.location += offset;
        sem.num_slots = 1;

        for (unsigned i = 0; i < state->num_channels; i++) {
                struct split_channel *ch = &state->channels[i];
                if (ch->sem.location == sem.location &&
                    ch->component == component)
                        return ch;
        }

        assert(state->num_channels < MAX_CHANNELS);
        struct split_channel *ch = &state->channels[state->num_channels++];
        ch->sem = sem;
        ch->type = nir_intrinsic_src_type(intr);
        ch->base = base;
        ch->component = component;
        for (int i = 0; i < 3; i++) {
                ch->var[i] = nir_local_variable_create(impl, glsl_uint_type(),
                                                       "split_strip");
        }
        return ch;
}

static bool
is_per_primitive(unsigned location)
{
        return location == VARYING_SLOT_VIEWPORT ||
               location == VARYING_SLOT_LAYER;
}

static void
split_emit_vertex(nir_builder *b, struct split_state *state)
{
        const unsigned n = state->prim_vertices;
        nir_def *count = nir_load_var(b, state->count);

        nir_def *emit = nir_uge_imm(b, count, n - 1);
        if (state->primitive_index) {
                nir_def *index = nir_load_var(b, state->primitive_index);
                nir_def *in_range =
                        nir_ult_imm(b, index, state->primitives_per_invocation);
                emit = nir_iand(b, emit, in_range);
                nir_store_var(b, state->primitive_index,
                              nir_iadd_imm(b, index, 1), 1);
        }

        nir_push_if(b, emit);
        {
                nir_def *odd = NULL;
                if (n == 3) {
                        odd = nir_ine_imm(b, nir_iand_imm(b, count, 1), 0);
                }
                for (unsigned v = 0; v < n; v++) {
                        unsigned from = v, from_odd = v;
                        if (n == 3 && state->provoking_last && v < 2)
                                from_odd = 1 - v;
                        else if (n == 3 && !state->provoking_last && v > 0)
                                from_odd = 3 - v;

                        for (unsigned i = 0; i < state->num_channels; i++) {
                                struct split_channel *ch = &state->channels[i];
                                nir_def *value;
                                if (is_per_primitive(ch->sem.location)) {
                                        value = nir_load_var(b, ch->var[n - 1]);
                                } else {
                                        value = nir_load_var(b, ch->var[n - 1 - from]);
                                        if (from != from_odd) {
                                                value = nir_bcsel(b, odd,
                                                        nir_load_var(b, ch->var[n - 1 - from_odd]),
                                                        value);
                                        }
                                }
                                nir_store_output(b, value, nir_imm_int(b, 0),
                                                 .base = ch->base,
                                                 .write_mask = 1,
                                                 .component = ch->component,
                                                 .src_type = ch->type,
                                                 .io_semantics = ch->sem);
                        }
                        nir_emit_vertex(b, .stream_id = 0);
                }
                nir_end_primitive(b, .stream_id = 0);
        }
        nir_pop_if(b, NULL);

        for (unsigned i = 0; i < state->num_channels; i++) {
                struct split_channel *ch = &state->channels[i];
                for (int j = n - 1; j > 0; j--) {
                        nir_store_var(b, ch->var[j],
                                      nir_load_var(b, ch->var[j - 1]), 1);
                }
        }
        nir_store_var(b, state->count, nir_iadd_imm(b, count, 1), 1);
}

static bool
split_strips(nir_shader *s, bool provoking_last, unsigned parts,
             unsigned primitives_per_invocation)
{
        const unsigned n = mesa_vertices_per_prim(s->info.gs.output_primitive);
        assert(n == 2 || n == 3);

        nir_function_impl *impl = nir_shader_get_entrypoint(s);
        struct split_state *state = rzalloc(NULL, struct split_state);
        state->prim_vertices = n;
        state->primitives_per_invocation = primitives_per_invocation;
        state->provoking_last = provoking_last;
        state->count = nir_local_variable_create(impl, glsl_uint_type(),
                                                 "strip_vertices");

        nir_builder b = nir_builder_create(impl);
        struct util_dynarray emits;
        util_dynarray_init(&emits, state);

        nir_foreach_block(block, impl) {
                nir_foreach_instr_safe(instr, block) {
                        if (instr->type != nir_instr_type_intrinsic)
                                continue;
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        b.cursor = nir_before_instr(instr);
                        switch (intr->intrinsic) {
                        case nir_intrinsic_store_output: {
                                struct split_channel *ch =
                                        get_channel(state, impl, intr);
                                nir_store_var(&b, ch->var[0],
                                              intr->src[0].ssa, 1);
                                nir_instr_remove(instr);
                                break;
                        }
                        case nir_intrinsic_load_invocation_id:
                                if (parts > 1) {
                                        b.cursor = nir_after_instr(instr);
                                        nir_def_rewrite_uses_after(&intr->def,
                                                nir_udiv_imm(&b, &intr->def, parts));
                                }
                                break;
                        case nir_intrinsic_emit_vertex:
                                util_dynarray_append(&emits, intr);
                                break;
                        case nir_intrinsic_end_primitive:
                                nir_store_var(&b, state->count,
                                              nir_imm_int(&b, 0), 1);
                                nir_instr_remove(instr);
                                break;
                        default:
                                break;
                        }
                }
        }

        b.cursor = nir_before_impl(impl);
        nir_store_var(&b, state->count, nir_imm_int(&b, 0), 1);
        if (parts > 1) {
                state->primitive_index =
                        nir_local_variable_create(impl, glsl_uint_type(),
                                                  "primitive_index");
                s->info.gs.invocations *= parts;
                BITSET_SET(s->info.system_values_read, SYSTEM_VALUE_INVOCATION_ID);
                nir_def *part = nir_umod_imm(&b, nir_load_invocation_id(&b), parts);
                nir_def *first = nir_imul_imm(&b, part, primitives_per_invocation);
                nir_def *first_vertex = nir_iadd_imm(&b, first, n - 1);
                nir_store_var(&b, state->primitive_index, nir_ineg(&b, first_vertex), 1);
        }

        util_dynarray_foreach(&emits, nir_intrinsic_instr *, emit) {
                b.cursor = nir_before_instr(&(*emit)->instr);
                split_emit_vertex(&b, state);
                nir_instr_remove(&(*emit)->instr);
        }

        s->info.gs.vertices_out = primitives_per_invocation * n;

        nir_progress(true, impl, nir_metadata_none);
        ralloc_free(state);

        NIR_PASS(_, s, nir_lower_vars_to_ssa);
        NIR_PASS(_, s, nir_opt_copy_prop);
        NIR_PASS(_, s, nir_opt_constant_folding);
        NIR_PASS(_, s, nir_opt_dead_cf);
        NIR_PASS(_, s, nir_opt_dce);
        return true;
}

static unsigned
gs_vertex_limit(const struct v3d_compile *c)
{
        const unsigned vertex_size =
                MAX2(6, 4 + c->gs_key->num_render_outputs) +
                c->gs_key->per_vertex_point_size;
        const unsigned max_size = 16 * 8 * V3D_CHANNELS;

        return MIN2(256, (max_size - 1) / (1 + vertex_size));
}

bool
v3d_nir_lower_gs_viewport(struct v3d_compile *c)
{
        nir_shader *s = c->s;
        if (!(s->info.outputs_written & VARYING_BIT_VIEWPORT))
                return !c->gs_key->viewport_order;

        struct gs_walk w = { .layer_is_viewport = true };
        walk_cf_list(&w, &nir_shader_get_entrypoint(s)->body);
        c->layer_is_viewport = w.layer_is_viewport;

        const unsigned n = mesa_vertices_per_prim(s->info.gs.output_primitive);
        const unsigned limit = gs_vertex_limit(c);
        c->split_strips = c->gs_key->is_coord ? c->gs_key->split_strips :
                (n > 1 && s->info.gs.vertices_out >= n && w.changes_in_strip);
        if (c->split_strips) {
                const unsigned primitives = s->info.gs.vertices_out - n + 1;
                const unsigned parts = DIV_ROUND_UP(primitives, limit / n);
                if (parts > 1 && (s->info.writes_memory ||
                                  parts * s->info.gs.invocations > 32))
                        return false;

                NIR_PASS(_, s, split_strips, c->gs_key->provoking_vertex_last,
                         parts, DIV_ROUND_UP(primitives, parts));
        }

        c->viewport_order = c->gs_key->viewport_order;
        return s->info.gs.vertices_out <= limit;
}

bool
v3d_nir_can_lower_viewport_order_fs(const nir_shader *s,
                                    const struct v3d_fs_key *key,
                                    const struct v3d_fs_prog_data *fs,
                                    unsigned primitive)
{
        unsigned channels = fs->num_inputs;
        if (fs->uses_implicit_point_line_varyings)
                channels += key->is_points ? 2 : 1;
        if (channels + v3d_viewport_order_varyings(primitive) > V3D_MAX_FS_INPUTS)
                return false;

        if (!s->info.fs.early_fragment_tests)
                return true;

        const uint64_t other_outputs =
                BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
                BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
        return !(s->info.writes_memory || s->info.fs.uses_discard ||
                 key->sample_alpha_to_coverage ||
                 s->info.fs.sample_mask_in_declared ||
                 s->info.fs.post_depth_coverage ||
                 BITSET_TEST(s->info.system_values_read,
                             SYSTEM_VALUE_SAMPLE_MASK_IN) ||
                 BITSET_TEST(s->info.system_values_read,
                             SYSTEM_VALUE_HELPER_INVOCATION) ||
                 s->info.uses_wide_subgroup_intrinsics ||
                 s->info.fs.needs_full_quad_helper_invocations ||
                 (s->info.outputs_written & other_outputs));
}

static nir_def *
load_fs_input(nir_builder *b, gl_varying_slot slot, unsigned component,
              unsigned num_components, enum glsl_interp_mode interpolation)
{
        nir_shader *s = b->shader;
        nir_variable *var =
                nir_find_variable_with_location(s, nir_var_shader_in, slot);
        if (!var) {
                var = nir_variable_create(s, nir_var_shader_in,
                                          glsl_vector_type(GLSL_TYPE_FLOAT,
                                                           num_components),
                                          "viewport_order");
                var->data.location = slot;
                var->data.location_frac = component;
                var->data.interpolation = interpolation;
                var->data.driver_location = s->num_inputs++;
                s->info.inputs_read |= BITFIELD64_BIT(slot);
        }

        return nir_load_input(b, num_components, 32, nir_imm_int(b, 0),
                              .base = var->data.driver_location,
                              .component = component,
                              .dest_type = nir_type_float32,
                              .io_semantics.location = slot,
                              .io_semantics.num_slots = 1);
}

static void
clip_depth_samples(nir_builder *b, nir_def *z, nir_def *w)
{
        static const float x[V3D_MAX_SAMPLES] = { -0.125f, 0.375f, -0.375f, 0.125f };
        static const float y[V3D_MAX_SAMPLES] = { -0.375f, -0.125f, 0.125f, 0.375f };
        nir_def *depth = nir_fdiv(b, z, w);
        nir_def *dx = nir_ddx(b, depth);
        nir_def *dy = nir_ddy(b, depth);
        nir_def *mask = nir_imm_int(b, 0);
        for (unsigned i = 0; i < V3D_MAX_SAMPLES; i++) {
                nir_def *offset = nir_fadd(b, nir_fmul_imm(b, dx, x[i]),
                                           nir_fmul_imm(b, dy, y[i]));
                nir_def *sample = nir_fadd(b, depth, offset);
                nir_def *outside = nir_flt(b, nir_imm_float(b, 1.0f),
                                           nir_fabs(b, sample));
                mask = nir_ior(b, mask, nir_bcsel(b, outside,
                                                 nir_imm_int(b, BITFIELD_BIT(i)),
                                                 nir_imm_int(b, 0)));
        }
        nir_demote_samples(b, mask);
}

bool
v3d_nir_lower_viewport_order_fs(nir_shader *s, bool triangles, bool pixel_msaa)
{
        nir_function_impl *impl = nir_shader_get_entrypoint(s);
        nir_builder b = nir_builder_at(nir_before_impl(impl));

        nir_def *w = nir_load_fep_w_v3d(&b, 32);
        nir_def *bounds = load_fs_input(&b, V3D_VIEWPORT_ORDER_SLOT_BOUNDS,
                                        triangles ? 0 : 2, triangles ? 3 : 1,
                                        INTERP_MODE_SMOOTH);
        nir_def *z = nir_channel(&b, bounds, triangles ? 2 : 0);
        nir_def *outside;
        if (triangles) {
                nir_def *xy = nir_fmax(&b, nir_fabs(&b, nir_channel(&b, bounds, 0)),
                                       nir_fabs(&b, nir_channel(&b, bounds, 1)));
                outside = nir_flt(&b, w, xy);
        } else {
                nir_def *rect = load_fs_input(&b, V3D_VIEWPORT_ORDER_SLOT_RECT,
                                              0, 4, INTERP_MODE_FLAT);
                nir_def *pos = load_fs_input(&b, VARYING_SLOT_POS,
                                             0, 4, INTERP_MODE_NONE);
                outside = nir_imm_false(&b);
                for (int i = 0; i < 2; i++) {
                        nir_def *distance =
                                nir_fabs(&b, nir_fsub(&b, nir_channel(&b, pos, i),
                                                      nir_channel(&b, rect, i)));
                        outside = nir_ior(&b, outside,
                                          nir_flt(&b, nir_channel(&b, rect, 2 + i),
                                                  distance));
                }
        }
        if (pixel_msaa && !s->info.fs.uses_sample_shading)
                clip_depth_samples(&b, z, w);
        else
                outside = nir_ior(&b, outside, nir_flt(&b, w, nir_fabs(&b, z)));
        nir_terminate_if(&b, outside);

        s->info.fs.uses_discard = true;
        s->info.fs.early_fragment_tests = false;

        return nir_progress(true, impl, nir_metadata_control_flow);
}
