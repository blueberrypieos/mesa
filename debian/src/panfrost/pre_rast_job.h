/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANLIB_PRE_RAST_JOB_H
#define PANLIB_PRE_RAST_JOB_H

#include "genxml/gen_macros.h"
#include "lib/pan_encoder.h"

#if PAN_ARCH < 9

/* Set the size of a compute job. A job without workgroups does nothing. */
static void
panlib_pack_compute_job(global uint8_t *job, uint32_t num_x, uint32_t num_y,
                        uint32_t size_x)
{
   if (!job)
      return;

   global struct mali_job_header_packed *header =
      (global struct mali_job_header_packed *)job;

   pan_unpack(header, JOB_HEADER, unpacked)
      ;

   pan_pack(header, JOB_HEADER, cfg) {
      memcpy(&cfg, &unpacked, sizeof(cfg));
      cfg.type = num_x && num_y ? MALI_JOB_TYPE_COMPUTE : MALI_JOB_TYPE_NULL;
   }

   if (num_x && num_y) {
      pan_pack_work_groups_compute(
         (global struct mali_invocation_packed *)(job + pan_section_offset(
                                                           COMPUTE_JOB,
                                                           INVOCATION)),
         num_x, num_y, 1, size_x, 1, 1, false, false);
   }
}

#endif

#endif
