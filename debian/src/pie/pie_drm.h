/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_DRM_H
#define MESA_PIE_DRM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <IOSurface/IOSurfaceRef.h>
#include <IOSurface/IOSurfaceTimeline.h>
#include <pie/gpud_gpu.h>
int pie_drm_open(uint32_t driver);
int pie_drm_current_context(void);
int pie_drm_device_error(void);
struct gpud_gpu_memory_limits pie_drm_memory_limits(void);
static inline uint32_t pie_drm_allocation_count(uint32_t max_bos)
{
   return max_bos >= 16384U ? 4096U : max_bos;
}
void pie_drm_memory_budget(uint64_t *used,uint64_t *budget);
uint64_t pie_drm_allocation_limit(uint64_t reserve);
int pie_drm_close(int context);
void *pie_drm_map(int context,uint32_t handle,uint64_t length);
int pie_drm_unmap(void *address,size_t length);
int pie_drm_surface_import(int context,IOSurfaceRef surface,uint32_t *handle,uint64_t *address,uint64_t *size);
int pie_drm_sync_merge(int context,uint32_t destination,const uint32_t *sources,uint32_t count);
#endif
