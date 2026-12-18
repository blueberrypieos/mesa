/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_VK_SYNC_H
#define PIE_VK_SYNC_H

#include <vulkan/vulkan_pie.h>
#include "vk_sync.h"

struct pie_vk_sync {
   struct vk_sync base;
   IOSurfaceTimelineRef timeline;
};

extern const struct vk_sync_type pie_vk_sync_type;

#endif
