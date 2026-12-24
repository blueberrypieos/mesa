/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef VULKAN_PIE_H_
#define VULKAN_PIE_H_

#include <IOSurface/IOSurfaceRef.h>
#include <IOSurface/IOSurfaceTimeline.h>
#include <vulkan/vulkan_core.h>

#define VK_PIE_iosurface 1
#define VK_PIE_IOSURFACE_SPEC_VERSION 2
#define VK_PIE_IOSURFACE_EXTENSION_NAME "VK_PIE_iosurface"

/* Use the PIE private VkStructureType range 2000000000 through 2000000999. */
#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE ((VkStructureType)2000000000)
#define VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_IOSURFACE_TIMELINE_INFO_PIE ((VkStructureType)2000000001)
#define VK_STRUCTURE_TYPE_PIE_WSI_IMPORT_RESERVED ((VkStructureType)2000000002)
#define VK_STRUCTURE_TYPE_IOSURFACE_PLANE_INFO_PIE ((VkStructureType)2000000003)

/* Chain to VkMemoryAllocateInfo with VkMemoryDedicatedAllocateInfo for a
 * single-level, single-layer 2D image. Bind at offset zero. The memory
 * retains ioSurface. Map with vkMapMemory to access the layout's bytes.
 * Mapping requires an IOSurface created with the default or write-combined
 * cache mode.
 *
 * The image has the size, modifier, pitch and offset of the IOSurface. An
 * IOSurface without planes starts at the base of its allocation.
 * allocationSize covers the image and is at most the IOSurface's allocation.
 * The image has the layout of the modifier. Create images for tiled
 * IOSurfaces with VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT.
 * An import that does not match returns VK_ERROR_INVALID_EXTERNAL_HANDLE.
 *
 *   DRM format                       VkFormat
 *   ARGB8888, XRGB8888               B8G8R8A8_UNORM, B8G8R8A8_SRGB
 *   ABGR8888, XBGR8888               R8G8B8A8 or A8B8G8R8_PACK32, UNORM or SRGB
 *   Since specification version 2:
 *   RGB565                           R5G6B5_UNORM_PACK16
 *   ARGB2101010, XRGB2101010         A2R10G10B10_UNORM_PACK32
 *   ABGR2101010, XBGR2101010         A2B10G10R10_UNORM_PACK32
 *   ABGR16161616F, XBGR16161616F     R16G16B16A16_SFLOAT
 *   R8, R16, GR88                    R8_UNORM, R16_UNORM, R8G8_UNORM
 */
typedef struct VkImportMemoryIOSurfaceInfoPIE {
    VkStructureType sType;
    const void *pNext;
    IOSurfaceRef ioSurface;
} VkImportMemoryIOSurfaceInfoPIE;

/* Since specification version 2. Chain to VkMemoryAllocateInfo with
 * VkImportMemoryIOSurfaceInfoPIE to import one plane of the IOSurface. The
 * image has that plane's size, pitch and offset. Without this structure the
 * plane is 0. YCbCr formats require this structure and
 * DRM_FORMAT_MOD_LINEAR:
 *
 *   DRM format    Plane    VkFormat
 *   NV12, NV16    0        R8_UNORM
 *                 1        R8G8_UNORM
 *   P010          0        R16_UNORM
 *                 1        R16G16_UNORM
 *   YUV420        0, 1, 2  R8_UNORM
 *   YUYV, UYVY    0        R8G8_UNORM with the plane's width, or
 *                          R8G8B8A8_UNORM with half the width, rounded up
 *
 * Several images can import planes of one IOSurface at the same time.
 */
typedef struct VkIOSurfacePlaneInfoPIE {
    VkStructureType sType;
    const void *pNext;
    uint32_t plane;
} VkIOSurfacePlaneInfoPIE;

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
