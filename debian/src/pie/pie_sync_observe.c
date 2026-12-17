/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#include "pie_sync_observe.h"
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && ATOMIC_LONG_LOCK_FREE == 2 &&
               ATOMIC_LLONG_LOCK_FREE == 2 && ATOMIC_BOOL_LOCK_FREE == 2,
               "Synchronization observations require lock-free atomics");

static atomic_uint enabled_state;
static atomic_uint next_record, dropped;
static atomic_uint_fast64_t next_identity = 1;
static struct pie_sync_observation observations[PIE_SYNC_OBSERVE_CAPACITY];
static atomic_bool published[PIE_SYNC_OBSERVE_CAPACITY];
static bool printed[PIE_SYNC_OBSERVE_CAPACITY];
static atomic_flag dumping = ATOMIC_FLAG_INIT;
static unsigned output_bytes, dumps;
static bool started;

static const char *const names[PIE_OBSERVE_KIND_COUNT] = {
   "invalid", "timeline.create", "timeline.install", "timeline.complete",
   "timeline.wait", "timeline.pending", "timeline.point", "timeline.result",
   "native.create", "native.set", "native.reset", "native.merge", "native.destroy",
   "native.block", "native.result", "submit.cookie", "submit.input", "submit.output",
   "submit.reply", "complete"
};

bool pie_sync_observe_enabled(void)
{
   unsigned state = atomic_load_explicit(&enabled_state, memory_order_acquire);
   if (!state) {
      unsigned expected = 0;
      if (atomic_compare_exchange_strong_explicit(&enabled_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
         int saved = errno;
         const char *value = getenv("PIE_VK_SYNC_OBSERVE");
         state = value && !strcmp(value, "1") ? 2 : 1;
         atomic_store_explicit(&enabled_state, state, memory_order_release);
         errno = saved;
      } else state = expected;
   }
   return state == 2;
}

uint64_t pie_sync_observe_id(void)
{
   return pie_sync_observe_enabled() ? atomic_fetch_add_explicit(&next_identity, 1, memory_order_relaxed) : 0;
}

void pie_sync_observe_record(const struct pie_sync_observation *record)
{
   if (!pie_sync_observe_enabled() || !record || !record->kind || record->kind >= PIE_OBSERVE_KIND_COUNT) return;
   unsigned index = atomic_load_explicit(&next_record, memory_order_relaxed);
   for (;;) {
      if (index == PIE_SYNC_OBSERVE_CAPACITY) {
         unsigned lost = atomic_load_explicit(&dropped, memory_order_relaxed);
         while (lost != UINT_MAX && !atomic_compare_exchange_weak_explicit(&dropped, &lost, lost + 1,
                                                   memory_order_relaxed, memory_order_relaxed)) {}
         return;
      }
      if (atomic_compare_exchange_weak_explicit(&next_record, &index, index + 1,
                                               memory_order_relaxed, memory_order_relaxed)) break;
   }
   observations[index] = *record;
   atomic_store_explicit(&published[index], true, memory_order_release);
}

unsigned pie_sync_observe_count(void)
{
   return atomic_load_explicit(&next_record, memory_order_relaxed);
}

unsigned pie_sync_observe_dropped(void)
{
   return atomic_load_explicit(&dropped, memory_order_relaxed);
}

bool pie_sync_observe_snapshot(unsigned index, struct pie_sync_observation *record)
{
   if (index >= PIE_SYNC_OBSERVE_CAPACITY || !record ||
       !atomic_load_explicit(&published[index], memory_order_acquire)) return false;
   *record = observations[index];
   return true;
}

static bool append_text(char *line, size_t *used, const char *text)
{
   while (*text) {
      if (*used == 256) return false;
      line[(*used)++] = *text++;
   }
   return true;
}

static bool append_number(char *line, size_t *used, uint64_t value)
{
   char digits[20];
   unsigned count = 0;
   do { digits[count++] = (char)('0' + value % 10); value /= 10; } while (value);
   while (count) {
      if (*used == 256) return false;
      line[(*used)++] = digits[--count];
   }
   return true;
}

static size_t format_record(char line[256], unsigned index, const struct pie_sync_observation *record)
{
   size_t used = 0;
#define TEXT(value) do { if (!append_text(line, &used, value)) return 0; } while (0)
#define NUMBER(key, value) do { TEXT(key); if (!append_number(line, &used, value)) return 0; } while (0)
   TEXT("pie-sync"); NUMBER(" n=", index + 1); TEXT(" k="); TEXT(names[record->kind]);
   NUMBER(" f=", record->flags); NUMBER(" c=", record->context); NUMBER(" o=", record->object);
   NUMBER(" v=", record->value); NUMBER(" a=", record->observed); NUMBER(" b=", record->extra);
   NUMBER(" j=", record->job); NUMBER(" q=", record->cookie); TEXT(" r=");
   if (record->result < 0) TEXT("-");
   if (!append_number(line, &used, record->result < 0 ? (uint64_t)-(int64_t)record->result : (uint64_t)record->result)) return 0;
   TEXT("\n");
#undef NUMBER
#undef TEXT
   return used;
}

static bool output(const char *data, size_t length)
{
   if (length > 65536U - output_bytes) return false;
   while (length) {
      ssize_t count = write(STDERR_FILENO, data, length);
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) return false;
      output_bytes += (unsigned)count;
      data += count;
      length -= (size_t)count;
   }
   return true;
}

void pie_sync_observe_dump(void)
{
   if (!pie_sync_observe_enabled() || atomic_flag_test_and_set_explicit(&dumping, memory_order_acquire)) return;
   int saved = errno;
   if (dumps == 8) goto done;
   dumps++;
   if (!started) {
      const char header[] = "pie-sync begin version=1 capacity=256 fields=c-context,o-object,v-target,a-observed,b-extra,j-job,q-cookie,r-result\n";
      if (!output(header, sizeof(header) - 1)) goto done;
      started = true;
   }
   unsigned count = pie_sync_observe_count(), complete = 0;
   for (unsigned index = 0; index < count; index++) {
      struct pie_sync_observation record;
      if (!pie_sync_observe_snapshot(index, &record)) continue;
      complete++;
      if (printed[index]) continue;
      char line[256];
      size_t length = format_record(line, index, &record);
      if (!length || !output(line, length)) goto done;
      printed[index] = true;
   }
   char footer[256]; size_t used = 0;
   if (append_text(footer, &used, "pie-sync end reserved=") && append_number(footer, &used, count) &&
       append_text(footer, &used, " published=") && append_number(footer, &used, complete) &&
       append_text(footer, &used, " dropped=") && append_number(footer, &used, pie_sync_observe_dropped()) &&
       append_text(footer, &used, "\n")) (void)output(footer, used);
done:
   errno = saved;
   atomic_flag_clear_explicit(&dumping, memory_order_release);
}
