/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_IOSURFACE_H
#define PIE_IOSURFACE_H

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <IOSurface/IOSurfacePIE.h>
#include <vulkan/vulkan_pie.h>
#include "drm-uapi/drm_fourcc.h"
#include "vk_device.h"
#include "vk_image.h"
#include "vk_internal_exts.h"
#include "pie_wsi.h"

struct pie_import_format {
   uint32_t fourcc;
   uint8_t planes, plane;
   VkFormat format;
   uint8_t cpp, element_size, element_width;
};

static const struct pie_import_format pie_import_formats[] = {
   { DRM_FORMAT_ARGB8888, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 4, 4, 1 },
   { DRM_FORMAT_ARGB8888, 0, 0, VK_FORMAT_B8G8R8A8_SRGB, 4, 4, 1 },
   { DRM_FORMAT_XRGB8888, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 4, 4, 1 },
   { DRM_FORMAT_XRGB8888, 0, 0, VK_FORMAT_B8G8R8A8_SRGB, 4, 4, 1 },
   { DRM_FORMAT_ABGR8888, 0, 0, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 1 },
   { DRM_FORMAT_ABGR8888, 0, 0, VK_FORMAT_R8G8B8A8_SRGB, 4, 4, 1 },
   { DRM_FORMAT_ABGR8888, 0, 0, VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_ABGR8888, 0, 0, VK_FORMAT_A8B8G8R8_SRGB_PACK32, 4, 4, 1 },
   { DRM_FORMAT_XBGR8888, 0, 0, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 1 },
   { DRM_FORMAT_XBGR8888, 0, 0, VK_FORMAT_R8G8B8A8_SRGB, 4, 4, 1 },
   { DRM_FORMAT_XBGR8888, 0, 0, VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_XBGR8888, 0, 0, VK_FORMAT_A8B8G8R8_SRGB_PACK32, 4, 4, 1 },
   { DRM_FORMAT_RGB565, 0, 0, VK_FORMAT_R5G6B5_UNORM_PACK16, 2, 2, 1 },
   { DRM_FORMAT_ARGB2101010, 0, 0, VK_FORMAT_A2R10G10B10_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_XRGB2101010, 0, 0, VK_FORMAT_A2R10G10B10_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_ABGR2101010, 0, 0, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_XBGR2101010, 0, 0, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 4, 1 },
   { DRM_FORMAT_ABGR16161616F, 0, 0, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 8, 1 },
   { DRM_FORMAT_XBGR16161616F, 0, 0, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 8, 1 },
   { DRM_FORMAT_R8, 0, 0, VK_FORMAT_R8_UNORM, 1, 1, 1 },
   { DRM_FORMAT_R16, 0, 0, VK_FORMAT_R16_UNORM, 2, 2, 1 },
   { DRM_FORMAT_GR88, 0, 0, VK_FORMAT_R8G8_UNORM, 2, 2, 1 },
   { DRM_FORMAT_YUYV, 0, 0, VK_FORMAT_R8G8_UNORM, 2, 4, 2 },
   { DRM_FORMAT_YUYV, 0, 0, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2 },
   { DRM_FORMAT_UYVY, 0, 0, VK_FORMAT_R8G8_UNORM, 2, 4, 2 },
   { DRM_FORMAT_UYVY, 0, 0, VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 2 },
   { DRM_FORMAT_NV12, 2, 0, VK_FORMAT_R8_UNORM, 1, 1, 1 },
   { DRM_FORMAT_NV12, 2, 1, VK_FORMAT_R8G8_UNORM, 2, 2, 1 },
   { DRM_FORMAT_NV16, 2, 0, VK_FORMAT_R8_UNORM, 1, 1, 1 },
   { DRM_FORMAT_NV16, 2, 1, VK_FORMAT_R8G8_UNORM, 2, 2, 1 },
   { DRM_FORMAT_P010, 2, 0, VK_FORMAT_R16_UNORM, 2, 2, 1 },
   { DRM_FORMAT_P010, 2, 1, VK_FORMAT_R16G16_UNORM, 4, 4, 1 },
   { DRM_FORMAT_YUV420, 3, 0, VK_FORMAT_R8_UNORM, 1, 1, 1 },
   { DRM_FORMAT_YUV420, 3, 1, VK_FORMAT_R8_UNORM, 1, 1, 1 },
   { DRM_FORMAT_YUV420, 3, 2, VK_FORMAT_R8_UNORM, 1, 1, 1 },
};

static inline const struct pie_import_format *
pie_find_import_format(uint32_t fourcc, uint32_t plane, VkFormat format)
{
   for (unsigned i = 0; i < ARRAY_SIZE(pie_import_formats); i++) {
      const struct pie_import_format *f = &pie_import_formats[i];
      if (f->fourcc == fourcc && f->plane == plane && f->format == format)
         return f;
   }
   return NULL;
}

static inline bool
pie_plane_matches(const struct pie_import_format *f, const struct vk_image *image,
                  uint64_t pitch, size_t width, size_t height, size_t element_size,
                  size_t element_width, size_t element_height, size_t plane_pitch)
{
   const uint32_t divisor = f->cpp == f->element_size ? f->element_width : 1;
   return width && image->extent.width == (width - 1) / divisor + 1 &&
          image->extent.height == height && element_size == f->element_size &&
          element_width == f->element_width && element_height == 1 &&
          plane_pitch == pitch;
}

static inline bool
pie_surface_starts_mapping(IOSurfaceRef surface)
{
   const uintptr_t base = (uintptr_t)IOSurfaceGetBaseAddress(surface);
   mach_vm_address_t address = base;
   mach_vm_size_t size;
   vm_region_submap_info_data_64_t region;
   mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
   natural_t depth = 0;
   return base &&
          mach_vm_region_recurse(mach_task_self(), &address, &size, &depth,
                                 (vm_region_recurse_info_t)&region, &count) == KERN_SUCCESS &&
          address == base && size >= IOSurfaceGetAllocSize(surface);
}

static inline VkResult
pie_validate_import(struct vk_device *device, const VkMemoryAllocateInfo *alloc,
                    const VkImportMemoryIOSurfaceInfoPIE *info)
{
   if (!device->enabled_extensions.PIE_iosurface && info->pNext != &pie_wsi_import)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   const VkIOSurfacePlaneInfoPIE *plane_info = NULL;
   for (const VkBaseInStructure *ext = (const VkBaseInStructure *)alloc->pNext; ext;
        ext = ext->pNext) {
      switch ((unsigned)ext->sType) {
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE:
         if ((const void *)ext != info)
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
         break;
      case VK_STRUCTURE_TYPE_IOSURFACE_PLANE_INFO_PIE:
         if (plane_info)
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
         plane_info = (const VkIOSurfacePlaneInfoPIE *)ext;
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
       image->drm_format_mod == DRM_FORMAT_MOD_INVALID ||
       image->drm_format_mod != IOSurfacePIEGetDRMModifier(surface))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   const uint32_t index = plane_info ? plane_info->plane : 0;
   const size_t planes = IOSurfaceGetPlaneCount(surface);
   const struct pie_import_format *format =
      pie_find_import_format(IOSurfacePIEGetDRMFormat(surface), index, image->format);
   if (!format || (format->planes ? planes != format->planes : planes > 1))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   const bool ycbcr = format->planes || format->element_width > 1;
   if (ycbcr && (!plane_info || image->drm_format_mod != DRM_FORMAT_MOD_LINEAR))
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
       layout.offset > alloc->allocationSize ||
       layout.size > alloc->allocationSize - layout.offset)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (image->drm_format_mod == DRM_FORMAT_MOD_LINEAR) {
      const uint64_t row = (uint64_t)image->extent.width * format->cpp;
      if (layout.rowPitch < row || layout.size < row ||
          image->extent.height - 1 > (layout.size - row) / layout.rowPitch)
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   if ((!planes || !ycbcr) &&
       !pie_plane_matches(format, image, layout.rowPitch, IOSurfaceGetWidth(surface),
                          IOSurfaceGetHeight(surface), IOSurfaceGetBytesPerElement(surface),
                          IOSurfaceGetElementWidth(surface), IOSurfaceGetElementHeight(surface),
                          IOSurfaceGetBytesPerRow(surface)))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (planes) {
      const uintptr_t base = (uintptr_t)IOSurfaceGetBaseAddress(surface);
      const uintptr_t plane = (uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface, index);
      if (!base || plane < base || plane - base != layout.offset ||
          !pie_plane_matches(format, image, layout.rowPitch,
                             IOSurfaceGetWidthOfPlane(surface, index),
                             IOSurfaceGetHeightOfPlane(surface, index),
                             IOSurfaceGetBytesPerElementOfPlane(surface, index),
                             IOSurfaceGetElementWidthOfPlane(surface, index),
                             IOSurfaceGetElementHeightOfPlane(surface, index),
                             IOSurfaceGetBytesPerRowOfPlane(surface, index)))
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   } else if (layout.offset ||
              (info->pNext != &pie_wsi_import && !pie_surface_starts_mapping(surface))) {
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   return VK_SUCCESS;
}

static inline const VkImportMemoryIOSurfaceInfoPIE *
pie_find_import_memory(const void *next)
{
   return (const VkImportMemoryIOSurfaceInfoPIE *)
      __vk_find_struct((void *)next, VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE);
}

#endif
