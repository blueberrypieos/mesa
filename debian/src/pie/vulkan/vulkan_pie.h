/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef VULKAN_PIE_H_
#define VULKAN_PIE_H_

#include <IOSurface/IOSurfaceRef.h>
#include <IOSurface/IOSurfaceTimeline.h>
#include <vulkan/vulkan_core.h>

#define VK_PIE_iosurface 1
#define VK_PIE_IOSURFACE_SPEC_VERSION 1
#define VK_PIE_IOSURFACE_EXTENSION_NAME "VK_PIE_iosurface"

/* Use the PIE private VkStructureType range 2000000000 through 2000000999. */
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE ((VkStructureType)2000000000)
#define VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_IOSURFACE_TIMELINE_INFO_PIE ((VkStructureType)2000000001)
#define VK_STRUCTURE_TYPE_PIE_WSI_IMPORT_RESERVED ((VkStructureType)2000000002)

/* Chain to VkMemoryAllocateInfo with VkMemoryDedicatedAllocateInfo for a
 * single-level, single-layer 2D image. Bind at offset zero. Use BGRA8 for
 * ARGB8888 or XRGB8888 and RGBA8 for ABGR8888 or XBGR8888. The memory
 * retains ioSurface. Map with vkMapMemory to access the layout's bytes.
 * Mapping requires an IOSurface created with the default or write-combined
 * cache mode.
 */
typedef struct VkImportMemoryIOSurfaceInfoPIE {
    VkStructureType sType;
    const void *pNext;
    IOSurfaceRef ioSurface;
} VkImportMemoryIOSurfaceInfoPIE;

/* Chain to VkSemaphoreCreateInfo with VkSemaphoreTypeCreateInfo set to
 * VK_SEMAPHORE_TYPE_TIMELINE. The semaphore retains the timeline and uses
 * its current value. Set initialValue to zero. A queue signal operation
 * makes its point pending before vkQueueSubmit returns. The timeline reaches
 * the value when the GPU work completes. Fence waits of the same submission
 * return after that signal in this process. Failed work leaves the point
 * pending and unsignalled.
 */
typedef struct VkImportSemaphoreIOSurfaceTimelineInfoPIE {
    VkStructureType sType;
    const void *pNext;
    IOSurfaceTimelineRef timeline;
} VkImportSemaphoreIOSurfaceTimelineInfoPIE;

#endif
