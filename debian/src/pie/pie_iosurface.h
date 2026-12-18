/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_IOSURFACE_H
#define PIE_IOSURFACE_H

#include <IOSurface/IOSurfacePIE.h>
#include <vulkan/vulkan_pie.h>
#include "drm-uapi/drm_fourcc.h"
#include "vk_device.h"
#include "vk_image.h"
#include "vk_internal_exts.h"
#include "pie_wsi.h"

static inline bool
pie_format_matches(VkFormat format, uint32_t fourcc)
{
   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return fourcc == DRM_FORMAT_ARGB8888 || fourcc == DRM_FORMAT_XRGB8888;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      return fourcc == DRM_FORMAT_ABGR8888 || fourcc == DRM_FORMAT_XBGR8888;
   default:
      return false;
   }
}

static inline VkResult
pie_validate_import(struct vk_device *device, const VkMemoryAllocateInfo *alloc,
                    const VkImportMemoryIOSurfaceInfoPIE *info)
{
   if (!device->enabled_extensions.PIE_iosurface && info->pNext != &pie_wsi_import)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   for (const VkBaseInStructure *ext = alloc->pNext; ext; ext = ext->pNext) {
      switch ((unsigned)ext->sType) {
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE:
         if ((const void *)ext != info)
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
         break;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         if (((const VkExportMemoryAllocateInfo *)ext)->handleTypes)
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
         break;
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
      case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_NV:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_ZIRCON_HANDLE_INFO_FUCHSIA:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_BUFFER_COLLECTION_FUCHSIA:
#ifdef VK_EXT_external_memory_metal
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT:
#endif
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO_NV:
      case VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA:
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
      }
   }

   IOSurfaceRef surface = info->ioSurface;
   const VkMemoryDedicatedAllocateInfo *dedicated =
      vk_find_struct_const(alloc->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (!surface || CFGetTypeID(surface) != IOSurfaceGetTypeID() ||
       !dedicated || !dedicated->image || dedicated->buffer ||
       !alloc->allocationSize || alloc->allocationSize > IOSurfaceGetAllocSize(surface))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   VK_FROM_HANDLE(vk_image, image, dedicated->image);
   if (image->base.device != device || image->image_type != VK_IMAGE_TYPE_2D ||
       !image->extent.width || !image->extent.height || image->extent.depth != 1 ||
       image->mip_levels != 1 || image->array_layers != 1 ||
       image->samples != VK_SAMPLE_COUNT_1_BIT ||
       (image->create_flags & (VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT)) ||
       !pie_format_matches(image->format, IOSurfacePIEGetDRMFormat(surface)) ||
       image->drm_format_mod == DRM_FORMAT_MOD_INVALID ||
       image->drm_format_mod != IOSurfacePIEGetDRMModifier(surface) ||
       image->extent.width != IOSurfaceGetWidth(surface) ||
       image->extent.height != IOSurfaceGetHeight(surface) ||
       IOSurfaceGetElementWidth(surface) != 1 || IOSurfaceGetElementHeight(surface) != 1 ||
       IOSurfaceGetBytesPerElement(surface) != 4 || IOSurfaceGetPlaneCount(surface) > 1)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   VkDevice handle = vk_device_to_handle(device);
   VkMemoryRequirements req;
   device->dispatch_table.GetImageMemoryRequirements(handle, dedicated->image, &req);
   if (alloc->allocationSize < req.size || alloc->memoryTypeIndex >= 32 ||
       !(req.memoryTypeBits & (1u << alloc->memoryTypeIndex)))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   const VkImageSubresource subresource = {
      .aspectMask = image->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT ?
                    VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT : VK_IMAGE_ASPECT_COLOR_BIT,
   };
   VkSubresourceLayout layout;
   device->dispatch_table.GetImageSubresourceLayout(handle, dedicated->image,
                                                   &subresource, &layout);
   if (!layout.size || !layout.rowPitch || layout.rowPitch > UINT32_MAX ||
       layout.rowPitch != IOSurfaceGetBytesPerRow(surface) ||
       layout.offset > alloc->allocationSize ||
       layout.size > alloc->allocationSize - layout.offset)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (image->drm_format_mod == DRM_FORMAT_MOD_LINEAR) {
      const uint64_t row = (uint64_t)image->extent.width * 4;
      if (layout.rowPitch < row || layout.size < row ||
          image->extent.height - 1 > (layout.size - row) / layout.rowPitch)
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   if (IOSurfaceGetPlaneCount(surface)) {
      uintptr_t base = (uintptr_t)IOSurfaceGetBaseAddress(surface);
      uintptr_t plane = (uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface, 0);
      if (!base || plane < base || plane - base != layout.offset ||
          IOSurfaceGetWidthOfPlane(surface, 0) != image->extent.width ||
          IOSurfaceGetHeightOfPlane(surface, 0) != image->extent.height ||
          IOSurfaceGetBytesPerElementOfPlane(surface, 0) != 4 ||
          IOSurfaceGetBytesPerRowOfPlane(surface, 0) != layout.rowPitch)
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   } else if (layout.offset) {
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   return VK_SUCCESS;
}

static inline const VkImportMemoryIOSurfaceInfoPIE *
pie_find_import_memory(const void *next)
{
   return __vk_find_struct((void *)next, VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE);
}

#endif
