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
#define PIE_DRM_JOB_POINTS 8
#ifdef PIE_ADRENO
#define PIE_MSM_JOB_END 1u
#endif
#ifdef __cplusplus
extern "C" {
#endif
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
#ifdef PIE_ADRENO
int pie_drm_wait_closing(int context);
#endif
int pie_drm_sync_merge(int context,uint32_t destination,const uint32_t *sources,uint32_t count);
int pie_drm_sync_set_point(int context,uint32_t handle,IOSurfaceTimelineRef timeline,uint64_t value);
int pie_drm_sync_get_points(int context,uint32_t handle,IOSurfaceTimelineRef *timelines,uint64_t *values,uint64_t *jobs,uint32_t capacity,uint32_t *count);
void *pie_drm_session_acquire(int context);
void pie_drm_session_release(void *session);
int pie_drm_session_status(void *session);
int pie_drm_session_job_status(void *session,uint64_t job);
void pie_drm_session_fail(void *session);
void pie_drm_fail_current(void);
void pie_drm_set_close_hook(void (*hook)(void));
struct pie_drm_fork_hooks { void (*prepare)(void), (*parent)(void), (*child)(void); };
void pie_drm_set_fork_hooks(const struct pie_drm_fork_hooks *hooks);
#ifdef __cplusplus
}
#endif
#endif
