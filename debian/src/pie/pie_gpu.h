/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_GPU_H
#define MESA_PIE_GPU_H
#include <IOSurface/IOSurfaceRef.h>
#include <IOSurface/IOSurfaceTimeline.h>
#include <pie/gpud_gpu.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
struct pie_gpu;
struct pie_gpu_bo {
   IOSurfaceRef surface;
   mach_port_t port;
   uint32_t handle;
   uint64_t address, size;
};
struct pie_gpu_point { IOSurfaceTimelineRef timeline; uint64_t value,job; };
int pie_gpu_open(uint32_t driver, struct pie_gpu **out);
void pie_gpu_shutdown(struct pie_gpu *gpu);
void pie_gpu_close(struct pie_gpu *gpu);
const struct gpud_gpu_backend_info *pie_gpu_backend(struct pie_gpu *gpu);
uint64_t pie_gpu_capabilities(struct pie_gpu *gpu);
const struct gpud_gpu_memory_limits *pie_gpu_memory_limits(struct pie_gpu *gpu);
int pie_gpu_get_memory_limits(struct pie_gpu *gpu,struct gpud_gpu_memory_limits *limits);
int pie_gpu_get_memory_limits_until(struct pie_gpu *gpu, struct gpud_gpu_memory_limits *limits,
                                    uint64_t deadline_ns);
int pie_gpu_error(struct pie_gpu *gpu);
uint64_t pie_gpu_completed(struct pie_gpu *gpu);
int pie_gpu_submit_result(struct pie_gpu *gpu,int error);
int pie_gpu_point_status(struct pie_gpu *gpu, const struct pie_gpu_point *point, bool pending);
int pie_gpu_wait_job(struct pie_gpu *gpu, uint64_t job, uint64_t timeout_ns);
int pie_gpu_job_status(struct pie_gpu *gpu,uint64_t job);
int pie_gpu_lock_until(pthread_mutex_t *mutex, uint64_t deadline_ns);
int pie_gpu_call_until(struct pie_gpu *gpu, struct gpud_gpu_call *call,
                       struct gpud_gpu_result_data *reply, uint64_t deadline_ns);
int pie_gpu_call(struct pie_gpu *gpu, struct gpud_gpu_call *call, struct gpud_gpu_result_data *reply);
int pie_gpu_bo_create_flags(struct pie_gpu *gpu,uint64_t size,struct pie_gpu_bo *bo,bool executable);
int pie_gpu_bo_create(struct pie_gpu *gpu, uint64_t size, struct pie_gpu_bo *bo);
int pie_gpu_bo_import(struct pie_gpu *gpu, IOSurfaceRef surface, struct pie_gpu_bo *bo);
int pie_gpu_bo_create_heap(struct pie_gpu *gpu,uint64_t size,struct pie_gpu_bo *bo);
int pie_gpu_bo_release(struct pie_gpu *gpu, struct pie_gpu_bo *bo);
#ifdef PIE_ADRENO
int pie_gpu_bo_release_until(struct pie_gpu *gpu, struct pie_gpu_bo *bo, uint64_t deadline_ns);
#endif
void *pie_gpu_bo_map(struct pie_gpu_bo *bo);
void pie_gpu_cpu_barrier(void);
int pie_gpu_bo_cpu_begin(struct pie_gpu_bo *bo);
int pie_gpu_bo_cpu_end(struct pie_gpu_bo *bo);
int pie_gpu_bo_wait(struct pie_gpu *gpu, uint32_t handle, uint64_t timeout_ns);
int pie_gpu_submit(struct pie_gpu *gpu, struct gpud_gpu_call *call,
                   const struct pie_gpu_point *inputs, uint32_t input_count,
                   const struct pie_gpu_point *outputs, uint32_t output_count,
                   uint64_t *job, uint64_t deadline_ns);
#endif
