/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_SYNC_H
#define MESA_PIE_SYNC_H
#include "pie_gpu.h"
struct pie_sync_pool;
int pie_sync_pool_create(struct pie_gpu *gpu,struct pie_sync_pool **out);
void pie_sync_pool_destroy(struct pie_sync_pool *pool);
int pie_sync_create(struct pie_sync_pool *pool,uint32_t flags,uint32_t *handle);
int pie_sync_destroy(struct pie_sync_pool *pool,uint32_t handle);
int pie_sync_reset(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count);
int pie_sync_signal(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count);
int pie_sync_wait(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count,int64_t deadline,uint32_t flags,uint32_t *first);
int pie_sync_merge(struct pie_sync_pool *pool,uint32_t destination,const uint32_t *sources,uint32_t count);
int pie_sync_set_point(struct pie_sync_pool *pool,uint32_t handle,IOSurfaceTimelineRef timeline,uint64_t value,uint64_t job);
int pie_sync_get_inputs(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count,struct pie_gpu_point *points,uint32_t capacity,uint32_t *point_count);
void pie_sync_points_release(struct pie_gpu_point *points,uint32_t count);
int pie_sync_get_points(struct pie_sync_pool *pool,uint32_t handle,struct pie_gpu_point *points,uint32_t capacity,uint32_t *count);
#endif
