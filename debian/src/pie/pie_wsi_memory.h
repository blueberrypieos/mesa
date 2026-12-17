/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_WSI_MEMORY_H
#define PIE_WSI_MEMORY_H

#include <IOSurface/IOSurfaceRef.h>
#include <vulkan/vulkan_core.h>

#define VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE ((VkStructureType)2000000000)

struct pie_import_memory_info {
   VkStructureType sType;
   const void *pNext;
   IOSurfaceRef surface;
};

static inline const struct pie_import_memory_info *
pie_find_import_memory(const void *next)
{
   for (const VkBaseInStructure *info = next; info; info = info->pNext) {
      if (info->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE)
         return (const void *)info;
   }
   return NULL;
}

#endif
