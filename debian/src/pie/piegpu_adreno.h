/* SPDX-License-Identifier: BSD-2-Clause */
/* Copyright (c) 2026 The Blueberry Pie OS Authors */
#ifndef PIEGPU_ADRENO_H
#define PIEGPU_ADRENO_H
#include <stdint.h>
/* Usage: The private opcodes of the driver that GET_BACKEND names piegpu-adreno.
 * Import, release and wait use the shared opcodes. An imported surface stays
 * mapped at the returned address until it is released, for every job of its
 * session. IMPORT_SURFACE takes no flags.
 *
 * SUBMIT runs command_count commands in order. call.blob holds one
 * piegpu_adreno_command for each, and nothing else. A command names the
 * handle of the surface that holds it, so a job can have more such surfaces
 * than call.bos has room for. call.bos lists the others that the job shares
 * with other sessions or that the client may release or wait for before the
 * job ends. It may be empty, and may list a command's surface too.
 * offset and size are in bytes, multiples of 4. A job that hangs the GPU
 * completes with GPUD_GPU_IO. The session's later jobs still run.
 *
 * GET_PARAM fills value. Parameters have the numbers of Linux's MSM_PARAM_*.
 * piegpu_adreno_param lists the ones that are answered. */
enum { PIEGPU_ADRENO_SUBMIT = 0x1000, PIEGPU_ADRENO_GET_PARAM = 0x1001 };
#define PIEGPU_ADRENO_MAX_COMMANDS 1024U
struct piegpu_adreno_submit { uint32_t command_count, reserved; };
struct piegpu_adreno_command { uint32_t bo, offset, size, reserved; };
struct piegpu_adreno_get_param { uint32_t param, reserved; uint64_t value; };
enum piegpu_adreno_param {
    PIEGPU_ADRENO_PARAM_GPU_ID = 0x01, PIEGPU_ADRENO_PARAM_GMEM_SIZE = 0x02,
    PIEGPU_ADRENO_PARAM_CHIP_ID = 0x03, PIEGPU_ADRENO_PARAM_MAX_FREQ = 0x04,
    PIEGPU_ADRENO_PARAM_GMEM_BASE = 0x06, PIEGPU_ADRENO_PARAM_FAULTS = 0x09,
    PIEGPU_ADRENO_PARAM_SUSPENDS = 0x0a, PIEGPU_ADRENO_PARAM_VA_START = 0x0e,
    PIEGPU_ADRENO_PARAM_VA_SIZE = 0x0f, PIEGPU_ADRENO_PARAM_HIGHEST_BANK_BIT = 0x10,
    PIEGPU_ADRENO_PARAM_UBWC_SWIZZLE = 0x12, PIEGPU_ADRENO_PARAM_MACROTILE_MODE = 0x13,
    PIEGPU_ADRENO_PARAM_UCHE_TRAP_BASE = 0x14,
};
#endif
