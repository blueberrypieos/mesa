/*
 * Copyright © 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/v3d_compiler.h"
#include "compiler/nir/nir_builder.h"

#define NUM_SLOT_COMPS (64 * 4)

struct tess_io_state {
        struct v3d_compile *c;
        BITSET_DECLARE(inputs, NUM_SLOT_COMPS);
        BITSET_DECLARE(output_reads, NUM_SLOT_COMPS);
        uint8_t input_row[NUM_SLOT_COMPS];
        uint8_t output_row[NUM_SLOT_COMPS];
        /* Components of the per-patch data. Those that only the control shader
         * reads come after the others.
         */
        uint32_t patch_mask[4];
        uint32_t patch_private[4];
};

static bool
is_patch_level(unsigned location)
{
        return location == VARYING_SLOT_TESS_LEVEL_OUTER ||
               location == VARYING_SLOT_TESS_LEVEL_INNER;
}

static bool
is_tess_io(const nir_intrinsic_instr *intr, mesa_shader_stage stage)
{
        switch (intr->intrinsic) {
        case nir_intrinsic_load_per_vertex_input:
        case nir_intrinsic_load_input:
                return true;
        case nir_intrinsic_load_per_vertex_output:
        case nir_intrinsic_load_output:
        case nir_intrinsic_store_per_vertex_output:
        case nir_intrinsic_store_output:
                return stage == MESA_SHADER_TESS_CTRL;
        default:
                return false;
        }
}

static bool
is_store(const nir_intrinsic_instr *intr)
{
        return intr->intrinsic == nir_intrinsic_store_output ||
               intr->intrinsic == nir_intrinsic_store_per_vertex_output;
}

static void
set_direct_slot(nir_builder *b, nir_intrinsic_instr *intr, unsigned slot)
{
        nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
        sem.location += slot;
        sem.num_slots = 1;
        nir_intrinsic_set_io_semantics(intr, sem);
        nir_src_rewrite(nir_get_io_offset_src(intr), nir_imm_int(b, 0));
}

static bool
lower_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
        if (!is_tess_io(intr, b->shader->info.stage))
                return false;

        nir_src *offset_src = nir_get_io_offset_src(intr);
        b->cursor = nir_before_instr(&intr->instr);

        if (nir_src_is_const(*offset_src)) {
                set_direct_slot(b, intr, nir_src_as_uint(*offset_src));
                return true;
        }

        nir_def *offset = offset_src->ssa;
        const unsigned num_slots = nir_intrinsic_io_semantics(intr).num_slots;
        nir_def *result = NULL;
        for (unsigned i = 0; i < num_slots; i++) {
                nir_def *match = nir_ieq_imm(b, offset, i);
                nir_if *nif = is_store(intr) ? nir_push_if(b, match) : NULL;
                nir_intrinsic_instr *slot =
                        nir_instr_as_intrinsic(nir_instr_clone(b->shader,
                                                               &intr->instr));
                nir_builder_instr_insert(b, &slot->instr);
                b->cursor = nir_before_instr(&slot->instr);
                set_direct_slot(b, slot, i);
                b->cursor = nir_after_instr(&slot->instr);
                if (nif)
                        nir_pop_if(b, nif);
                else
                        result = result ?
                                nir_bcsel(b, match, &slot->def, result) :
                                &slot->def;
        }
        if (result)
                nir_def_rewrite_uses(&intr->def, result);
        nir_instr_remove(&intr->instr);
        return true;
}

static unsigned
slot_comp(const nir_intrinsic_instr *intr)
{
        return nir_intrinsic_io_semantics(intr).location * 4 +
               nir_intrinsic_component(intr);
}

static unsigned
patch_comp(const nir_intrinsic_instr *intr)
{
        return slot_comp(intr) - VARYING_SLOT_PATCH0 * 4;
}

static bool
gather(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
        struct tess_io_state *state = data;
        if (!is_tess_io(intr, b->shader->info.stage) || is_store(intr))
                return false;

        switch (intr->intrinsic) {
        case nir_intrinsic_load_per_vertex_input:
                BITSET_SET(state->inputs, slot_comp(intr));
                break;
        case nir_intrinsic_load_per_vertex_output:
                BITSET_SET(state->output_reads, slot_comp(intr));
                break;
        default:
                if (!is_patch_level(nir_intrinsic_io_semantics(intr).location)) {
                        unsigned comp = patch_comp(intr);
                        uint32_t bit = BITFIELD_BIT(comp % 32);
                        if (b->shader->info.stage == MESA_SHADER_TESS_EVAL)
                                state->patch_mask[comp / 32] |= bit;
                        else if (!(state->patch_mask[comp / 32] & bit))
                                state->patch_private[comp / 32] |= bit;
                }
                break;
        }
        return false;
}

static unsigned
mask_rank(const uint32_t *mask, unsigned comp)
{
        unsigned rank = 0;
        for (unsigned i = 0; i < comp / 32; i++)
                rank += util_bitcount(mask[i]);
        if (comp % 32)
                rank += util_bitcount(mask[comp / 32] & BITFIELD_MASK(comp % 32));
        return rank;
}

static int
patch_word(const struct tess_io_state *state, unsigned comp)
{
        const uint32_t bit = BITFIELD_BIT(comp % 32);
        if (state->patch_mask[comp / 32] & bit)
                return V3D_PATCH_HEADER_WORDS + mask_rank(state->patch_mask, comp);
        if (state->patch_private[comp / 32] & bit) {
                return V3D_PATCH_HEADER_WORDS + mask_rank(state->patch_mask, 128) +
                       mask_rank(state->patch_private, comp);
        }
        return 0xff;
}

static nir_def *
clamp_level(nir_builder *b, nir_def *level, bool inner)
{
        nir_def *max = nir_imm_float(b, 64.0f);
        nir_def *inf = nir_imm_int(b, 0x7f800000);
        if (!inner)
                return nir_bcsel(b, nir_ieq(b, level, inf), max, level);

        nir_def *finite = nir_ult(b, nir_iand_imm(b, level, 0x7fffffff), inf);
        return nir_bcsel(b, finite, level,
                         nir_bcsel(b, nir_ieq(b, level, inf), max,
                                   nir_imm_float(b, 1.0f)));
}

static bool
assign(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
        struct tess_io_state *state = data;
        if (!is_tess_io(intr, b->shader->info.stage))
                return false;

        b->cursor = nir_before_instr(&intr->instr);

        const unsigned location = nir_intrinsic_io_semantics(intr).location;
        int row;
        switch (intr->intrinsic) {
        case nir_intrinsic_load_per_vertex_input:
                row = state->input_row[slot_comp(intr)];
                break;
        case nir_intrinsic_load_per_vertex_output:
        case nir_intrinsic_store_per_vertex_output:
                row = state->output_row[slot_comp(intr)];
                break;
        default:
                if (is_patch_level(location)) {
                        const bool inner =
                                location == VARYING_SLOT_TESS_LEVEL_INNER;
                        const unsigned comp = nir_intrinsic_component(intr);
                        if (comp >= (inner ? 2 : 4)) {
                                row = 0xff;
                                break;
                        }
                        row = comp + (inner ? V3D_PATCH_WORD_LEVEL_INNER :
                                              V3D_PATCH_WORD_LEVEL_OUTER);
                        if (is_store(intr)) {
                                nir_src_rewrite(&intr->src[0],
                                                clamp_level(b, intr->src[0].ssa,
                                                            inner));
                        }
                        break;
                }
                row = patch_word(state, patch_comp(intr));
                break;
        }

        if (is_store(intr) &&
            (row == 0xff || !(nir_intrinsic_write_mask(intr) & 1))) {
                nir_instr_remove(&intr->instr);
                return true;
        }

        nir_intrinsic_set_base(intr, row);
        return true;
}

/* Turns the inputs and outputs of a control shader and the inputs of an
 * evaluation shader into scalar accesses with a constant VPM row, or a
 * constant word of the per-patch data, in the base index.
 */
bool
v3d_nir_lower_tess_io(nir_shader *s, struct v3d_compile *c)
{
        struct tess_io_state state = { .c = c };
        memset(state.input_row, 0xff, sizeof(state.input_row));
        memset(state.output_row, 0xff, sizeof(state.output_row));

        NIR_PASS(_, s, nir_opt_constant_folding);
        nir_shader_intrinsics_pass(s, lower_offset, nir_metadata_none, NULL);

        if (s->info.stage == MESA_SHADER_TESS_CTRL) {
                memcpy(state.patch_mask, c->tcs_key->patch_outputs,
                       sizeof(state.patch_mask));
        }

        nir_shader_intrinsics_pass(s, gather, nir_metadata_all, &state);

        unsigned i;
        BITSET_FOREACH_SET(i, state.inputs, NUM_SLOT_COMPS) {
                if (c->num_inputs >= V3D_MAX_ANY_STAGE_INPUTS) {
                        c->compilation_result = V3D_COMPILATION_FAILED;
                        return true;
                }
                state.input_row[i] = c->num_inputs;
                c->input_slots[c->num_inputs++] =
                        v3d_slot_from_slot_and_component(i / 4, i % 4);
        }

        c->num_patch_words = V3D_PATCH_HEADER_WORDS;
        for (i = 0; i < 4; i++)
                c->num_patch_words += util_bitcount(state.patch_mask[i]) +
                                      util_bitcount(state.patch_private[i]);
        if (c->num_patch_words > V3D_MAX_PATCH_WORDS) {
                c->compilation_result = V3D_COMPILATION_FAILED;
                return true;
        }
        memcpy(c->patch_mask, state.patch_mask, sizeof(c->patch_mask));

        if (s->info.stage == MESA_SHADER_TESS_CTRL) {
                uint32_t rows = 0;
                for (i = 0; i < c->tcs_key->num_used_outputs; i++) {
                        struct v3d_varying_slot slot = c->tcs_key->used_outputs[i];
                        state.output_row[slot.slot_and_component] = rows++;
                }
                BITSET_FOREACH_SET(i, state.output_reads, NUM_SLOT_COMPS) {
                        if (state.output_row[i] == 0xff)
                                state.output_row[i] = rows++;
                }
                c->vpm_output_size = MAX2(rows, 1);
        }

        nir_shader_intrinsics_pass(s, assign, nir_metadata_control_flow, &state);
        return true;
}
