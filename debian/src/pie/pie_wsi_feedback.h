/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_WSI_FEEDBACK_H
#define PIE_WSI_FEEDBACK_H

#include <stdbool.h>
#include <stdint.h>

struct pie_wsi_feedback {
   uint32_t tranche_formats, pending_seen, pending_scanout;
   uint32_t formats, scanout;
   bool tranche_scanout;
};

static inline void
pie_wsi_feedback_end_tranche(struct pie_wsi_feedback *feedback)
{
   uint32_t fresh = feedback->tranche_formats & ~feedback->pending_seen;
   feedback->pending_seen |= fresh;
   if (feedback->tranche_scanout)
      feedback->pending_scanout |= fresh;
   feedback->tranche_formats = 0;
   feedback->tranche_scanout = false;
}

static inline void
pie_wsi_feedback_done(struct pie_wsi_feedback *feedback)
{
   feedback->formats = feedback->pending_seen;
   feedback->scanout = feedback->pending_scanout;
   feedback->pending_seen = feedback->pending_scanout = 0;
}

static inline bool
pie_wsi_feedback_scanout(const struct pie_wsi_feedback *feedback,
                          uint32_t supported, uint32_t format)
{
   return (feedback->scanout & supported & format) != 0;
}

#define PIE_WSI_SCANOUT_RETRY_NS 1000000000ULL
#define PIE_WSI_SCANOUT_RETRIES 5U

struct pie_wsi_scanout_retry {
   uint64_t retry_at;
   unsigned failures;
};

static inline bool
pie_wsi_scanout_retry_allowed(const struct pie_wsi_scanout_retry *retry, uint64_t now)
{
   return retry->failures == 0 || now >= retry->retry_at;
}

static inline uint64_t
pie_wsi_scanout_retry_failed(struct pie_wsi_scanout_retry *retry, uint64_t now)
{
   if (retry->failures < PIE_WSI_SCANOUT_RETRIES + 1)
      retry->failures++;
   if (retry->failures > PIE_WSI_SCANOUT_RETRIES) {
      retry->retry_at = UINT64_MAX;
      return 0;
   }
   uint64_t delay = PIE_WSI_SCANOUT_RETRY_NS << (retry->failures - 1);
   retry->retry_at = now > UINT64_MAX - delay ? UINT64_MAX : now + delay;
   return delay;
}

static inline void
pie_wsi_scanout_retry_reset(struct pie_wsi_scanout_retry *retry)
{
   retry->failures = 0;
   retry->retry_at = 0;
}

#endif
