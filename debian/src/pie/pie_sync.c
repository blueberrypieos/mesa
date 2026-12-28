/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#include "pie_sync.h"
#include "pie_sync_observe.h"
#include <IOKit/IOReturn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>
#define MAX_SYNCS 4096U
#define MAX_POINTS 64U
struct payload { unsigned refs,count;struct pie_gpu_point points[]; };
struct syncobj {uint32_t handle;struct payload *payload;};
struct pie_sync_pool {
   struct pie_gpu *gpu;
   pthread_mutex_t lock;
   pthread_cond_t changed;
   uint64_t changes;
   struct syncobj objects[MAX_SYNCS];
   uint32_t next;
   uint64_t observe_id;
};
static uint64_t now_ns(void)
{
   struct timespec time;if(clock_gettime(CLOCK_MONOTONIC,&time))return UINT64_MAX;
   if(time.tv_sec<0||time.tv_nsec<0||time.tv_nsec>=1000000000||(uint64_t)time.tv_sec>(UINT64_MAX-(uint64_t)time.tv_nsec)/1000000000)return UINT64_MAX;
   return (uint64_t)time.tv_sec*1000000000+(uint64_t)time.tv_nsec;
}
static struct syncobj *lookup(struct pie_sync_pool *pool,uint32_t handle)
{
   if(!handle)return NULL;
   for(unsigned i=0;i<MAX_SYNCS;i++)if(pool->objects[i].handle==handle)return &pool->objects[i];
   return NULL;
}
static void release(struct payload *payload)
{
   if(!payload||--payload->refs)return;
   for(unsigned i=0;i<payload->count;i++)CFRelease(payload->points[i].timeline);
   free(payload);
}
static void set_payload(struct pie_sync_pool *pool, struct syncobj *object, struct payload *payload)
{
   release(object->payload);
   object->payload = payload;
   pool->changes++;
   pthread_cond_broadcast(&pool->changed);
}
static struct payload *point_payload(IOSurfaceTimelineRef timeline,uint64_t value,uint64_t job)
{
   struct payload *payload = calloc(1, sizeof(*payload) + sizeof(struct pie_gpu_point));
   if (!payload) return NULL;
   payload->refs=payload->count=1;payload->points[0]=(struct pie_gpu_point){(IOSurfaceTimelineRef)CFRetain(timeline),value,job};return payload;
}
int pie_sync_pool_create(struct pie_gpu *gpu,struct pie_sync_pool **out)
{
   struct pie_sync_pool *pool=calloc(1,sizeof(*pool));if(!pool)return ENOMEM;
   int error=pthread_mutex_init(&pool->lock,NULL);if(error){free(pool);return error;}
   error = pthread_cond_init(&pool->changed, NULL);
   if (error) {
      pthread_mutex_destroy(&pool->lock);
      free(pool);
      return error;
   }
   pool->gpu=gpu;pool->observe_id=pie_sync_observe_id();*out=pool;return 0;
}
void pie_sync_pool_destroy(struct pie_sync_pool *pool)
{
   if(!pool)return;
   for(unsigned i=0;i<MAX_SYNCS;i++)release(pool->objects[i].payload);
   pthread_cond_destroy(&pool->changed);
   pthread_mutex_destroy(&pool->lock);free(pool);
}
int pie_sync_create(struct pie_sync_pool *pool,uint32_t flags,uint32_t *handle)
{
   if(!handle||(flags&~1U))return EINVAL;
   struct payload *payload=NULL;
   if(flags&1){IOSurfaceTimelineRef timeline=IOSurfaceTimelineCreate(1);if(!timeline)return ENOMEM;payload=point_payload(timeline,1,0);CFRelease(timeline);if(!payload)return ENOMEM;}
   pthread_mutex_lock(&pool->lock);struct syncobj *free_slot=NULL;
   for(unsigned i=0;i<MAX_SYNCS;i++)if(!pool->objects[i].handle){free_slot=&pool->objects[i];break;}
   if(!free_slot||pool->next==UINT32_MAX){release(payload);pthread_mutex_unlock(&pool->lock);return ENOSPC;}
   *handle=++pool->next;*free_slot=(struct syncobj){*handle,payload};
   PIE_SYNC_OBSERVE(PIE_OBSERVE_NATIVE_CREATE,.context=pool->observe_id,.object=*handle,.flags=flags);
   pthread_mutex_unlock(&pool->lock);return 0;
}
int pie_sync_destroy(struct pie_sync_pool *pool,uint32_t handle)
{
   pthread_mutex_lock(&pool->lock);struct syncobj *object=lookup(pool,handle);
   if(!object){pthread_mutex_unlock(&pool->lock);return ENOENT;}
   PIE_SYNC_OBSERVE(PIE_OBSERVE_NATIVE_DESTROY,.context=pool->observe_id,.object=handle);
   release(object->payload);memset(object,0,sizeof(*object));pthread_mutex_unlock(&pool->lock);return 0;
}
int pie_sync_set_point(struct pie_sync_pool *pool,uint32_t handle,IOSurfaceTimelineRef timeline,uint64_t value,uint64_t job)
{
   if(!timeline||!value)return EINVAL;
   struct payload *payload=point_payload(timeline,value,job);if(!payload)return ENOMEM;
   pthread_mutex_lock(&pool->lock);struct syncobj *object=lookup(pool,handle);
   if(!object){release(payload);pthread_mutex_unlock(&pool->lock);return ENOENT;}
   set_payload(pool, object, payload);
   PIE_SYNC_OBSERVE(PIE_OBSERVE_NATIVE_SET,.context=pool->observe_id,.object=handle,
      .value=value,.extra=IOSurfaceTimelineGetID(timeline),.job=job);
   pthread_mutex_unlock(&pool->lock);return 0;
}
int pie_sync_reset(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count)
{
   if(count>MAX_SYNCS||(count&&!handles))return EINVAL;
   pthread_mutex_lock(&pool->lock);
   for(unsigned i=0;i<count;i++)if(!lookup(pool,handles[i])){pthread_mutex_unlock(&pool->lock);return ENOENT;}
   for(unsigned i=0;i<count;i++){
      struct syncobj *object=lookup(pool,handles[i]);release(object->payload);object->payload=NULL;
      PIE_SYNC_OBSERVE(PIE_OBSERVE_NATIVE_RESET,.context=pool->observe_id,.object=handles[i]);
   }
   pthread_mutex_unlock(&pool->lock);return 0;
}
int pie_sync_signal(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count)
{
   if(count>MAX_SYNCS||(count&&!handles))return EINVAL;
   if(!count)return 0;
   IOSurfaceTimelineRef timeline=IOSurfaceTimelineCreate(1);if(!timeline)return ENOMEM;
   int error=0;for(unsigned i=0;i<count;i++){error=pie_sync_set_point(pool,handles[i],timeline,1,0);if(error)break;}
   CFRelease(timeline);return error;
}
int pie_sync_merge(struct pie_sync_pool *pool,uint32_t destination,const uint32_t *sources,uint32_t count)
{
   if (count > MAX_SYNCS || (count && !sources)) return EINVAL;
   if(!count)return pie_sync_signal(pool,&destination,1);
   size_t capacity = count < MAX_POINTS ? count : MAX_POINTS;
   struct payload *merged = calloc(1, sizeof(*merged) + capacity * sizeof(struct pie_gpu_point));
   if (!merged) return ENOMEM;
   merged->refs = 1;
   int error=0;pthread_mutex_lock(&pool->lock);struct syncobj *dest=lookup(pool,destination);
   if(!dest){error=ENOENT;goto done;}
   for(unsigned i=0;i<count;i++){
      struct syncobj *source=lookup(pool,sources[i]);
      if(!source){error=ENOENT;goto done;}
      if(!source->payload){error=EINVAL;goto done;}
      for(unsigned j=0;j<source->payload->count;j++){
         struct pie_gpu_point point=source->payload->points[j];bool found=false;
         for (unsigned k = 0; k < merged->count; k++) {
            if (merged->points[k].timeline == point.timeline &&
                merged->points[k].value == point.value && merged->points[k].job == point.job) {
               found = true;
               break;
            }
         }
         if(found)continue;
         if (merged->count == capacity && capacity >= MAX_POINTS) {
            unsigned keep = 0;
            for (unsigned k = 0; k < merged->count; k++) {
               struct pie_gpu_point old = merged->points[k];
               int status = pie_gpu_point_status(pool->gpu, &old, false);
               if (!status && old.job)
                  status = pie_gpu_job_status(pool->gpu, old.job);
               if (!status) {
                  CFRelease(old.timeline);
               } else {
                  merged->points[keep++] = old;
                  if (status != EAGAIN && !error)
                     error = status;
               }
            }
            merged->count = keep;
            if (error)
               goto done;
         }
         if (merged->count == capacity) {
            if (capacity > UINT32_MAX / 2) {
               error = ENOMEM;
               goto done;
            }
            capacity *= 2;
            struct payload *grown = realloc(merged, sizeof(*merged) + capacity * sizeof(point));
            if (!grown) {
               error = ENOMEM;
               goto done;
            }
            merged = grown;
         }
         merged->points[merged->count++]=(struct pie_gpu_point){(IOSurfaceTimelineRef)CFRetain(point.timeline),point.value,point.job};
      }
   }
   set_payload(pool, dest, merged);
   if(pie_sync_observe_enabled())for(unsigned i=0;i<merged->count;i++){
      struct pie_gpu_point point=merged->points[i];
      PIE_SYNC_OBSERVE(PIE_OBSERVE_NATIVE_MERGE,.context=pool->observe_id,.object=destination,
         .flags=i,.value=point.value,.observed=merged->count,
         .extra=IOSurfaceTimelineGetID(point.timeline),.job=point.job);
   }
   merged=NULL;
done:
   release(merged);
   pthread_mutex_unlock(&pool->lock);
   return error;
}
int pie_sync_wait(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count,int64_t deadline,uint32_t flags,uint32_t *first)
{
   if(count>MAX_SYNCS||(count&&!handles)||(flags&~7U)||deadline<0)return EINVAL;
   if(!count)return 0;
   bool observing=deadline>0&&pie_sync_observe_enabled(),blocked=false;
   struct pie_sync_observation last;
   if(observing)last=(struct pie_sync_observation){.context=pool->observe_id,.object=handles[0],.flags=flags,.cookie=count};
#define OBSERVE_BLOCK(reason, handle_value, timeline_value, target_value, observed_value, job_value) do { \
   if(observing){ \
      last=(struct pie_sync_observation){.kind=PIE_OBSERVE_NATIVE_BLOCK,.context=pool->observe_id, \
         .object=(handle_value),.flags=flags|((reason)<<16),.value=(target_value),.observed=(observed_value), \
         .extra=(timeline_value)?IOSurfaceTimelineGetID(timeline_value):0,.job=(job_value),.cookie=count}; \
      if(!blocked){pie_sync_observe_record(&last);blocked=true;} \
   } \
} while(0)
#define OBSERVE_RETURN(code) do { \
   int observed_result=(code); \
   if(observing){last.kind=PIE_OBSERVE_NATIVE_RESULT;last.result=observed_result;pie_sync_observe_record(&last);} \
   return observed_result; \
} while(0)
   for(;;){
      int error=pie_gpu_error(pool->gpu);if(error)OBSERVE_RETURN(error);
      bool all=true,any=false;
      uint64_t pending_job = 0;
      pthread_mutex_lock(&pool->lock);
      const uint64_t changes = pool->changes;
      for(unsigned i=0;i<count;i++){
         struct syncobj *object=lookup(pool,handles[i]);if(!object){pthread_mutex_unlock(&pool->lock);OBSERVE_RETURN(ENOENT);}
         bool ready=object->payload!=NULL;
         if(!ready)OBSERVE_BLOCK(1U,handles[i],NULL,0,0,0);
         if(!ready&&!(flags&2)){pthread_mutex_unlock(&pool->lock);OBSERVE_RETURN(EINVAL);}
         if(ready)for(unsigned j=0;j<object->payload->count;j++){
            struct pie_gpu_point point=object->payload->points[j];
            error = pie_gpu_point_status(pool->gpu, &point, flags & 4);
            if (error && error != EAGAIN) {
               pthread_mutex_unlock(&pool->lock);
               OBSERVE_RETURN(error);
            }
            if (error == EAGAIN) {
               OBSERVE_BLOCK(2U,handles[i],point.timeline,point.value,0,point.job);
               if (count == 1 && !(flags & 4) && point.job && now_ns() < (uint64_t)deadline &&
                   pie_gpu_job_status(pool->gpu, point.job) == EAGAIN)
                  pending_job = point.job;
               ready = false;
               continue;
            }
            if(!(flags&4)&&point.job){
               int status=pie_gpu_job_status(pool->gpu,point.job);
               if(status==EAGAIN){
                  OBSERVE_BLOCK(3U,handles[i],point.timeline,point.value,point.value,point.job);
                  if (count == 1)
                     pending_job = point.job;
                  ready = false;
                  continue;
               }
               if(status){pthread_mutex_unlock(&pool->lock);OBSERVE_RETURN(status);}
            }
         }
         all&=ready;
         if(ready&&!any){any=true;if(first)*first=i;}
      }
      pthread_mutex_unlock(&pool->lock);
      if ((flags & 1) ? all : any) {
         if (!(flags & 4)) pie_gpu_cpu_barrier();
         OBSERVE_RETURN(0);
      }
      uint64_t now = now_ns();
      if (now >= (uint64_t)deadline) OBSERVE_RETURN(ETIMEDOUT);
      if (pending_job) {
         error = pie_gpu_wait_job(pool->gpu, pending_job, (uint64_t)deadline - now);
         if (error) OBSERVE_RETURN(error);
         continue;
      }
      uint64_t delay=(uint64_t)deadline-now;if(delay>1000000)delay=1000000;
      pthread_mutex_lock(&pool->lock);
      if (pool->changes == changes)
         pthread_cond_timedwait_relative_np(&pool->changed, &pool->lock,
                                            &(struct timespec){0, (long)delay});
      pthread_mutex_unlock(&pool->lock);
   }
#undef OBSERVE_RETURN
#undef OBSERVE_BLOCK
}
void pie_sync_points_release(struct pie_gpu_point *points,uint32_t count)
{
   for(unsigned i=0;i<count;i++)CFRelease(points[i].timeline);
}
int pie_sync_get_inputs(struct pie_sync_pool *pool,const uint32_t *handles,uint32_t count,struct pie_gpu_point *points,uint32_t capacity,uint32_t *point_count)
{
   if(count>MAX_SYNCS||(count&&!handles)||!point_count||!points||!capacity)return EINVAL;
   *point_count=0;
   if (count > MAX_POINTS)
      return pie_sync_wait(pool, handles, count, INT64_MAX, 2 | 1, NULL);
   int error=pie_sync_wait(pool,handles,count,INT64_MAX,2|4|1,NULL);if(error)return error;
   pthread_mutex_lock(&pool->lock);
   for(unsigned i=0;i<count;i++){
      struct syncobj *object=lookup(pool,handles[i]);
      if(!object||!object->payload){error=EINVAL;goto done;}
      for(unsigned j=0;j<object->payload->count;j++){
         struct pie_gpu_point point=object->payload->points[j];
         int status = pie_gpu_point_status(pool->gpu, &point, false);
         if (!status) continue;
         if (status != EAGAIN) { error = status; goto done; }
         bool found = false;
         for (unsigned k = 0; k < *point_count; k++) {
            if (points[k].timeline == point.timeline && points[k].value == point.value) {
               found = true;
               break;
            }
         }
         if(found)continue;
         if(*point_count==capacity){error=E2BIG;goto done;}
         points[(*point_count)++]=(struct pie_gpu_point){(IOSurfaceTimelineRef)CFRetain(point.timeline),point.value,point.job};
      }
   }
done:
   pthread_mutex_unlock(&pool->lock);
   if(error){pie_sync_points_release(points,*point_count);*point_count=0;}
   if(error==E2BIG)error=pie_sync_wait(pool,handles,count,INT64_MAX,2|1,NULL);
   return error;
}
int pie_sync_get_points(struct pie_sync_pool *pool,uint32_t handle,struct pie_gpu_point *points,uint32_t capacity,uint32_t *count)
{
   if(!points||!count)return EINVAL;
   *count=0;
   pthread_mutex_lock(&pool->lock);
   struct syncobj *object=lookup(pool,handle);
   int error=!object?ENOENT:!object->payload?EINVAL:object->payload->count>capacity?E2BIG:0;
   for(unsigned i=0;!error&&i<object->payload->count;i++){
      struct pie_gpu_point point=object->payload->points[i];
      points[i]=(struct pie_gpu_point){(IOSurfaceTimelineRef)CFRetain(point.timeline),point.value,point.job};
      ++*count;
   }
   pthread_mutex_unlock(&pool->lock);
   return error;
}
