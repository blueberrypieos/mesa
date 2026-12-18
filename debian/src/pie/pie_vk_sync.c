/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */

#include "pie_vk_sync.h"
#include "pie_wsi.h"
#include "pie_drm.h"
#include "util/os_time.h"
#include "vk_device.h"

const VkBaseInStructure pie_wsi_import = {
   .sType = VK_STRUCTURE_TYPE_PIE_WSI_IMPORT_RESERVED,
};

static IOSurfaceTimelineRef
pie_timeline(struct vk_sync *sync)
{
   return ((struct pie_vk_sync *)sync)->timeline;
}

static VkResult
pie_timeline_init(struct vk_device *device, struct vk_sync *sync, uint64_t initial)
{
   return VK_SUCCESS;
}

static void
pie_timeline_finish(struct vk_device *device, struct vk_sync *sync)
{
   CFRelease(pie_timeline(sync));
}

static VkResult
pie_timeline_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   if (IOSurfaceTimelineSignal(pie_timeline(sync), value) != KERN_SUCCESS)
      return vk_device_set_lost(device, "IOSurfaceTimeline signal failed");
   return VK_SUCCESS;
}

static VkResult
pie_timeline_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value)
{
   if (pie_drm_device_error())
      return vk_device_set_lost(device, "GPU session failed before an IOSurfaceTimeline read");
   IOSurfaceTimelineRef timeline = pie_timeline(sync);
   uint64_t current = IOSurfaceTimelineGetValue(timeline);
   if (!current && IOSurfaceTimelineWait(timeline, 0, 0, 0) != KERN_SUCCESS)
      return vk_device_set_lost(device, "IOSurfaceTimeline value read failed");
   *value = current;
   return VK_SUCCESS;
}

static VkResult
pie_timeline_wait_many(struct vk_device *device, uint32_t count,
                       const struct vk_sync_wait *waits,
                       enum vk_sync_wait_flags flags, uint64_t deadline)
{
   IOSurfaceTimelineRef timelines[64];
   uint64_t values[64];
   const bool any = flags & VK_SYNC_WAIT_ANY;
   uint32_t first = 0;
   while (first < count) {
      if (vk_device_is_lost_no_report(device))
         return VK_ERROR_DEVICE_LOST;
      if (pie_drm_device_error())
         return vk_device_set_lost(device, "GPU session failed during IOSurfaceTimeline wait");

      uint32_t n = MIN2(count - first, 64u);
      for (uint32_t i = 0; i < n; i++) {
         timelines[i] = pie_timeline(waits[first + i].sync);
         values[i] = waits[first + i].wait_value;
      }
      uint64_t now = os_time_get_nano();
      uint64_t delay = deadline > now ? MIN2(deadline - now, 10000000ull) : 0;
      if (any && count > 64)
         delay = first ? 0 : MIN2(delay, 1000000ull);
      kern_return_t kr = n == 1 ?
         IOSurfaceTimelineWait(timelines[0], values[0], 0, delay) :
         IOSurfaceTimelineWaitMultiple(timelines, values, n,
                                       any ? 0 : kIOSurfaceTimelineWaitAll, delay, NULL);
      if (kr != KERN_SUCCESS && kr != kIOReturnTimeout)
         return vk_device_set_lost(device, "IOSurfaceTimeline wait failed");
      if (kr == KERN_SUCCESS && any)
         return VK_SUCCESS;
      if (kr == KERN_SUCCESS || any)
         first += n;
      if (first == count) {
         if (!any)
            return VK_SUCCESS;
         first = 0;
      }
      if (kr == kIOReturnTimeout && (!any || !first) &&
          (uint64_t)os_time_get_nano() >= deadline)
         return VK_TIMEOUT;
   }
   return VK_SUCCESS;
}

const struct vk_sync_type pie_vk_sync_type = {
   .size = sizeof(struct pie_vk_sync),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY | VK_SYNC_FEATURE_WAIT_PENDING,
   .init = pie_timeline_init,
   .finish = pie_timeline_finish,
   .signal = pie_timeline_signal,
   .get_value = pie_timeline_get_value,
   .wait_many = pie_timeline_wait_many,
};
