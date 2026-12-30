/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
/* Modified 2026-12-30: Limit scan-out retries and check for a returning pool. */
#ifndef PIE_WSI_FEEDBACK_H
#define PIE_WSI_FEEDBACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "drm-uapi/drm_fourcc.h"

#define PIE_WSI_PAIRS 16U

struct pie_wsi_pair {
   uint32_t format;
   bool scanout;
   uint64_t modifier;
};

/* Format and modifier pairs, best first. */
struct pie_wsi_pairs {
   struct pie_wsi_pair pair[PIE_WSI_PAIRS];
   unsigned count;
};

struct pie_wsi_feedback {
   struct pie_wsi_pairs current, pending;
   unsigned tranche_start;
   bool tranche_scanout;
};

static inline void
pie_wsi_pairs_add(struct pie_wsi_pairs *pairs, uint32_t format, uint64_t modifier)
{
   if (pairs->count < PIE_WSI_PAIRS)
      pairs->pair[pairs->count++] = (struct pie_wsi_pair) {
         .format = format,
         .modifier = modifier,
      };
}

static inline bool
pie_wsi_pairs_contain(const struct pie_wsi_pairs *pairs, unsigned count,
                      const struct pie_wsi_pair *pair)
{
   for (unsigned i = 0; i < count; i++) {
      if (pairs->pair[i].format == pair->format &&
          pairs->pair[i].modifier == pair->modifier &&
          pairs->pair[i].scanout == pair->scanout)
         return true;
   }
   return false;
}

static inline void
pie_wsi_feedback_end_tranche(struct pie_wsi_feedback *feedback)
{
   struct pie_wsi_pairs *pending = &feedback->pending;
   unsigned end = pending->count;
   pending->count = feedback->tranche_start;
   for (unsigned i = feedback->tranche_start; i < end; i++) {
      struct pie_wsi_pair pair = pending->pair[i];
      if (feedback->tranche_scanout &&
          pie_wsi_pairs_contain(pending, pending->count, &pair))
         continue;
      pair.scanout = feedback->tranche_scanout;
      if (!pie_wsi_pairs_contain(pending, pending->count, &pair))
         pending->pair[pending->count++] = pair;
   }
   feedback->tranche_start = pending->count;
   feedback->tranche_scanout = false;
}

static inline void
pie_wsi_feedback_done(struct pie_wsi_feedback *feedback)
{
   feedback->current = feedback->pending;
   feedback->pending.count = 0;
   feedback->tranche_start = 0;
}

static inline bool
pie_wsi_feedback_scanout(const struct pie_wsi_feedback *feedback)
{
   for (unsigned i = 0; i < feedback->current.count; i++) {
      if (feedback->current.pair[i].scanout)
         return true;
   }
   return false;
}

/* Return the first allowed pair for format. */
static inline const struct pie_wsi_pair *
pie_wsi_pairs_choose(const struct pie_wsi_pairs *pairs, uint32_t format,
                     bool scanout, bool linear, bool tiled)
{
   for (unsigned i = 0; i < pairs->count; i++) {
      const struct pie_wsi_pair *pair = &pairs->pair[i];
      if (pair->format == format && (scanout || !pair->scanout) &&
          (pair->modifier == DRM_FORMAT_MOD_LINEAR ? linear :
           pair->modifier == DRM_FORMAT_MOD_BROADCOM_UIF && tiled))
         return pair;
   }
   return NULL;
}

#define PIE_WSI_IMAGE_ALIGNMENT 16384
#define PIE_WSI_SCANOUT_RETRY_NS 1000000000ULL
#define PIE_WSI_SCANOUT_RETRIES 5U
#define PIE_WSI_SCANOUT_MAX_NS (PIE_WSI_SCANOUT_RETRY_NS << (PIE_WSI_SCANOUT_RETRIES - 1))

struct pie_wsi_pool {
   uint64_t next, free_bytes, largest;
   bool known;
};

struct pie_wsi_scanout_retry {
   struct pie_wsi_pair pair;
   uint64_t retry_at, earliest, bytes;
   uint32_t count;
   unsigned failures;
   bool pool_seen;
};

static inline bool
pie_wsi_scanout_retry_allowed(const struct pie_wsi_scanout_retry *retry, uint64_t now)
{
   return retry->failures == 0 || now >= retry->retry_at;
}

static inline uint64_t
pie_wsi_scanout_deadline(uint64_t now, uint64_t delay)
{
   return now > UINT64_MAX - delay ? UINT64_MAX : now + delay;
}

static inline uint64_t
pie_wsi_scanout_retry_failed(struct pie_wsi_scanout_retry *retry, uint64_t now)
{
   if (retry->failures < PIE_WSI_SCANOUT_RETRIES) {
      retry->failures++;
   } else if (!retry->pool_seen) {
      retry->failures = PIE_WSI_SCANOUT_RETRIES + 1;
      retry->earliest = pie_wsi_scanout_deadline(now, PIE_WSI_SCANOUT_MAX_NS);
      retry->retry_at = UINT64_MAX;
      return 0;
   }
   uint64_t delay = PIE_WSI_SCANOUT_RETRY_NS << (retry->failures - 1);
   retry->earliest = pie_wsi_scanout_deadline(now, PIE_WSI_SCANOUT_RETRY_NS);
   retry->retry_at = pie_wsi_scanout_deadline(now, delay);
   return delay;
}

static inline void
pie_wsi_scanout_retry_reset(struct pie_wsi_scanout_retry *retry)
{
   *retry = (struct pie_wsi_scanout_retry) {0};
}

#endif
