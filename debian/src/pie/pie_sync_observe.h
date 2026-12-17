/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_SYNC_OBSERVE_H
#define MESA_PIE_SYNC_OBSERVE_H
#include <stdbool.h>
#include <stdint.h>

#define PIE_SYNC_OBSERVE_CAPACITY 256U

enum pie_sync_observe_kind {
   PIE_OBSERVE_TIMELINE_CREATE = 1,
   PIE_OBSERVE_TIMELINE_INSTALL,
   PIE_OBSERVE_TIMELINE_COMPLETE,
   PIE_OBSERVE_TIMELINE_WAIT,
   PIE_OBSERVE_TIMELINE_PENDING,
   PIE_OBSERVE_TIMELINE_POINT,
   PIE_OBSERVE_TIMELINE_RESULT,
   PIE_OBSERVE_NATIVE_CREATE,
   PIE_OBSERVE_NATIVE_SET,
   PIE_OBSERVE_NATIVE_RESET,
   PIE_OBSERVE_NATIVE_MERGE,
   PIE_OBSERVE_NATIVE_DESTROY,
   PIE_OBSERVE_NATIVE_BLOCK,
   PIE_OBSERVE_NATIVE_RESULT,
   PIE_OBSERVE_SUBMIT_COOKIE,
   PIE_OBSERVE_SUBMIT_INPUT,
   PIE_OBSERVE_SUBMIT_OUTPUT,
   PIE_OBSERVE_SUBMIT_REPLY,
   PIE_OBSERVE_COMPLETE,
   PIE_OBSERVE_KIND_COUNT
};

struct pie_sync_observation {
   uint32_t kind, flags;
   uint64_t context, object, value, observed, extra, job, cookie;
   int32_t result;
};

bool pie_sync_observe_enabled(void);
uint64_t pie_sync_observe_id(void);
void pie_sync_observe_record(const struct pie_sync_observation *record);
unsigned pie_sync_observe_count(void);
unsigned pie_sync_observe_dropped(void);
bool pie_sync_observe_snapshot(unsigned index, struct pie_sync_observation *record);
/* Release all synchronization, transport and timeline mutexes before calling. */
void pie_sync_observe_dump(void);

#define PIE_SYNC_OBSERVE(kind_value, ...) do { \
   if (pie_sync_observe_enabled()) { \
      const struct pie_sync_observation pie_observation = { .kind = (kind_value), __VA_ARGS__ }; \
      pie_sync_observe_record(&pie_observation); \
   } \
} while (0)

#endif
