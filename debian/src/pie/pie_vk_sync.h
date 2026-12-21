/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_VK_SYNC_H
#define PIE_VK_SYNC_H

#include <vulkan/vulkan_pie.h>
#include "vk_sync.h"

struct pie_vk_sync {
   struct vk_sync base;
   IOSurfaceTimelineRef timeline;
   struct pie_vk_sync *next;
};

extern const struct vk_sync_type pie_vk_sync_type;
void pie_vk_sync_track(struct vk_sync *sync);

struct pie_vk_sync_op {
   struct pie_vk_sync_op *next;
   uint64_t generation;
   const struct vk_sync_signal *signals;
   uint32_t signal_count;
};

VkResult pie_vk_sync_promise(struct vk_device *device, const struct vk_sync_signal *signals,
                             uint32_t count);
void pie_vk_sync_fail_device(struct vk_device *device);
void pie_vk_sync_fail(struct vk_sync *sync, uint64_t value);
void pie_vk_sync_release(struct vk_sync *sync, uint64_t value);
void pie_vk_sync_register_begin(struct pie_vk_sync_op *op, const struct vk_sync_signal *signals,
                                uint32_t count);
void pie_vk_sync_register_end(struct pie_vk_sync_op *op);
VkResult pie_vk_sync_settle(struct vk_device *device);
VkResult pie_vk_sync_settle_fences(struct vk_device *device, struct vk_sync *const *fences,
                                   uint32_t count);
void pie_vk_sync_publish(void);
VkResult pie_vk_sync_signal_after(struct vk_device *device, struct vk_sync *done,
                                  const struct vk_sync_signal *signals, uint32_t count,
                                  struct pie_vk_sync_op *op);
VkResult pie_vk_sync_import_wait(struct vk_device *device, struct vk_sync *point,
                                 struct vk_sync *sync, uint64_t value);

#endif
