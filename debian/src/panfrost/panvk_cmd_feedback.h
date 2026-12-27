/*
 * Copyright (c) 2026 The Blueberry Pie OS Authors
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_FEEDBACK_H
#define PANVK_CMD_FEEDBACK_H

#include <stdbool.h>
#include <stdint.h>

#define PANVK_FEEDBACK_BUFFERS 4
#define PANVK_FEEDBACK_STREAMS 4

/* Transform feedback, and the queries that count primitives */
struct panvk_cmd_feedback_state {
   bool active;

   struct {
      uint64_t addr;
      uint32_t size;
   } buffers[PANVK_FEEDBACK_BUFFERS];

   /* GPU memory with the next free byte of each buffer */
   uint64_t offsets;

   /* Addresses of the active queries, or zero */
   uint64_t stream_queries[PANVK_FEEDBACK_STREAMS];
   uint64_t prim_queries[PANVK_FEEDBACK_STREAMS];

   /* Primitives of direct draws that are not in prim_queries[0] yet */
   uint64_t direct_prims;

   /* The current draw runs the last stage only for its output */
   bool capture;
};

/* Compile-time state: the outputs that are captured */
struct panvk_feedback_output {
   uint16_t src_offset_B;
   uint16_t dst_offset_B;
   uint16_t words;
   uint16_t buffer;
};

struct panvk_feedback_info {
   uint8_t buffers_written;
   uint8_t buffer_streams[PANVK_FEEDBACK_BUFFERS];
   uint8_t _pad[3];
   uint16_t strides_B[PANVK_FEEDBACK_BUFFERS];
   uint16_t output_ends_B[PANVK_FEEDBACK_BUFFERS];
   uint32_t nr_outputs;
   struct panvk_feedback_output outputs[];
};

static inline size_t
panvk_feedback_info_size(uint32_t nr_outputs)
{
   return sizeof(struct panvk_feedback_info) +
          nr_outputs * sizeof(struct panvk_feedback_output);
}

#endif
