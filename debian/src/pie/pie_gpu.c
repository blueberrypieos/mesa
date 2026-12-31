/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#include "pie_sync_observe.h"
#include "pie_gpu.h"
#include "pie_gpu_import.h"
#include "pie_protocol.h"
#include <pie/gpud_client_death.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOReturn.h>
#include <servers/bootstrap.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
_Static_assert(GPUD_GPU_VERSION==1&&GPUD_GPU_MAX_FENCES==8,"GPU protocol version");
_Static_assert(sizeof(struct gpud_gpu_memory_limits)==120,"GPU memory policy layout");
_Static_assert(sizeof(struct gpud_gpu_request)==18216&&sizeof(struct gpud_gpu_reply)==568&&sizeof(struct gpud_gpu_event)==64,"GPU message layout");
struct pie_gpu {
   mach_port_t server, reply, events;
   pthread_mutex_t rpc_lock, jobs_lock;
   pthread_cond_t job_done;
   unsigned job_waiters;
   struct {uint64_t cookie,job;bool complete,acknowledged;} jobs[GPUD_GPU_MAX_JOBS];
   uint64_t highest_job;
   pthread_t receiver;
   bool receiver_started;
   bool death_watched;
   atomic_bool server_dead;
   atomic_bool stopping;
   atomic_bool closing;
   atomic_int error;
   atomic_uint_fast64_t completed;
   uint64_t session, next_request, capabilities;
   struct gpud_gpu_backend_info backend;
   struct gpud_gpu_memory_limits memory_limits;
};
static int native_error(uint32_t result)
{
   if (result == (uint32_t)-ECANCELED)
      return ECANCELED;
   switch (result) {
   case GPUD_GPU_OK: return 0;
   case GPUD_GPU_PERM: return EPERM;
   case GPUD_GPU_NOENT: return ENOENT;
   case GPUD_GPU_BIG: return E2BIG;
   case GPUD_GPU_NOMEM: return ENOMEM;
   case GPUD_GPU_ACCESS: return EACCES;
   case GPUD_GPU_FAULT: return EFAULT;
   case GPUD_GPU_BUSY: return EBUSY;
   case GPUD_GPU_NODEV: return ENODEV;
   case GPUD_GPU_INVALID: return EINVAL;
   case GPUD_GPU_NOSPC: return ENOSPC;
   case GPUD_GPU_RANGE: return ERANGE;
   case GPUD_GPU_TIME: case GPUD_GPU_TIMEDOUT: return ETIMEDOUT;
   case GPUD_GPU_NOTSUP: return ENOTSUP;
   case GPUD_GPU_CANCELLED: return ECANCELED;
   default: return EIO;
   }
}
static bool fatal_locked(struct pie_gpu *gpu, int error)
{
   if (error == ETIMEDOUT) error = EIO;
   int expected = 0;
   if (!atomic_compare_exchange_strong(&gpu->error, &expected, error)) return false;
   if (gpu->job_waiters) pthread_cond_broadcast(&gpu->job_done);
   return true;
}
static bool fatal(struct pie_gpu *gpu, int error)
{
   pthread_mutex_lock(&gpu->jobs_lock);
   bool first = fatal_locked(gpu, error);
   pthread_mutex_unlock(&gpu->jobs_lock);
   return first;
}
static void session_lost(struct pie_gpu *gpu)
{
   if (atomic_load(&gpu->closing) || !fatal(gpu, ENODEV)) return;
   if (gpu->session)
      fprintf(stderr, "Mesa PIE: GPU service ended session %llu; device lost\n", (unsigned long long)gpu->session);
   else
      fprintf(stderr, "Mesa PIE: GPU service ended before it replied; device lost\n");
}
static inline int client_watch_no_senders(mach_port_t port)
{
    mach_port_t previous=MACH_PORT_NULL;
    kern_return_t error=mach_port_request_notification(mach_task_self(),port,MACH_NOTIFY_NO_SENDERS,1,
        port,MACH_MSG_TYPE_MAKE_SEND_ONCE,&previous);
    if (MACH_PORT_VALID(previous)) mach_port_deallocate(mach_task_self(),previous);
    return error?-EIO:0;
}
static int kernel_notice(const mach_msg_header_t *header, size_t capacity, size_t size)
{
   size_t offset = (header->msgh_size + 3ULL) & ~3ULL;
   if ((header->msgh_bits & MACH_MSGH_BITS_COMPLEX) || header->msgh_size != size ||
       offset > capacity || capacity - offset < sizeof(mach_msg_audit_trailer_t))
      return -EPROTO;
   const mach_msg_audit_trailer_t *audit = (const void *)((const char *)header + offset);
   const audit_token_t zero = {0};
   if (audit->msgh_trailer_type != MACH_MSG_TRAILER_FORMAT_0 ||
       audit->msgh_trailer_size < sizeof(*audit) ||
       memcmp(&audit->msgh_audit, &zero, sizeof(zero)))
      return -EPROTO;
   return 1;
}
static int client_reply_notice(mach_msg_header_t *header, size_t capacity)
{
   if (header->msgh_id == MACH_NOTIFY_PORT_DELETED)
      return kernel_notice(header, capacity, offsetof(mach_port_deleted_notification_t, trailer));
   return client_death_notice(header, capacity, MACH_PORT_NULL);
}
static void *receive_events(void *context)
{
   struct pie_gpu *gpu = context;
   while (!atomic_load(&gpu->stopping)) {
      union { struct gpud_gpu_event event; unsigned char bytes[sizeof(struct gpud_gpu_event) + sizeof(mach_msg_max_trailer_t)]; } message = {0};
      kern_return_t result = mach_msg(&message.event.header, CLIENT_DEATH_RECEIVE,
                                      0, sizeof(message), gpu->events, 100, MACH_PORT_NULL);
      if (result == MACH_RCV_TIMED_OUT) continue;
      if (result) { if (!atomic_load(&gpu->stopping)) fatal(gpu, EIO); break; }
      int notice = client_death_notice(&message.event.header, sizeof(message), gpu->server);
      if (notice) {
         if (notice == 1) { atomic_store(&gpu->server_dead, true); fatal(gpu, ENODEV); break; }
         if (notice < 0) { mach_msg_destroy(&message.event.header); fatal(gpu, -notice); break; }
         continue;
      }
      if (message.event.header.msgh_id == MACH_NOTIFY_NO_SENDERS) {
         if (kernel_notice(&message.event.header, sizeof(message),
                           offsetof(mach_no_senders_notification_t, trailer)) < 0) {
            mach_msg_destroy(&message.event.header);
            fatal(gpu, EPROTO);
            break;
         }
         session_lost(gpu);
         break;
      }
      const struct gpud_gpu_event *event = &message.event;
      if (PIE_PROTOCOL_CHECK(event->header.msgh_bits&MACH_MSGH_BITS_COMPLEX,==,0)||
          PIE_PROTOCOL_CHECK(event->header.msgh_size,==,sizeof(*event))||
          PIE_PROTOCOL_CHECK(event->header.msgh_id,==,GPUD_GPU_EVENT_ID)||
          PIE_PROTOCOL_CHECK(event->version,==,GPUD_GPU_VERSION)||
          PIE_PROTOCOL_CHECK(event->kind,==,GPUD_GPU_COMPLETE)||PIE_PROTOCOL_CHECK(event->reserved,==,0)||
          PIE_PROTOCOL_CHECK(event->session,==,gpu->session)||
          PIE_PROTOCOL_CHECK(event->job,!=,0)||PIE_PROTOCOL_CHECK(event->cookie,!=,0)) {
         mach_msg_destroy(&message.event.header); fatal(gpu, EPROTO); break;
      }
      bool matched=false,observed_complete=false,observed_acknowledged=false;
      unsigned observed_slot=GPUD_GPU_MAX_JOBS;
      pthread_mutex_lock(&gpu->jobs_lock);
      for(unsigned i=0;i<GPUD_GPU_MAX_JOBS;i++)if(gpu->jobs[i].cookie==event->cookie){
         observed_slot=i;
         if(pie_sync_observe_enabled()){
            observed_complete=gpu->jobs[i].complete;observed_acknowledged=gpu->jobs[i].acknowledged;
         }
         if(PIE_PROTOCOL_CHECK(gpu->jobs[i].complete,==,false)||
            (gpu->jobs[i].job&&PIE_PROTOCOL_CHECK(event->job,==,gpu->jobs[i].job)))fatal_locked(gpu,EPROTO);
         else {
            gpu->jobs[i].job = event->job;
            gpu->jobs[i].complete = true;
            atomic_fetch_add(&gpu->completed, 1);
            if (event->result)
               fatal_locked(gpu, native_error(event->result));
            else if (gpu->job_waiters)
               pthread_cond_broadcast(&gpu->job_done);
         }
         matched=true;break;
      }
      if (PIE_PROTOCOL_CHECK(matched,==,true))
         fatal_locked(gpu, EPROTO);
      pthread_mutex_unlock(&gpu->jobs_lock);
      PIE_SYNC_OBSERVE(PIE_OBSERVE_COMPLETE,.context=gpu->session,.object=observed_slot,
         .flags=(unsigned)matched|((unsigned)observed_complete<<1)|((unsigned)observed_acknowledged<<2),
         .job=event->job,.cookie=event->cookie,.result=(int32_t)event->result);
   }
   return NULL;
}
static unsigned rpc_timeout_ms(uint64_t deadline_ns, unsigned limit)
{
   if (!deadline_ns) return limit;
   struct timespec time;
   if (clock_gettime(CLOCK_MONOTONIC, &time)) return 0;
   uint64_t now = (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
   if (now >= deadline_ns) return 0;
   uint64_t ms = (deadline_ns - now) / 1000000;
   return ms < limit ? (unsigned)ms : limit;
}
int pie_gpu_lock_until(pthread_mutex_t *mutex, uint64_t deadline_ns)
{
   if (!deadline_ns) return pthread_mutex_lock(mutex);
   int error;
   while ((error = pthread_mutex_trylock(mutex)) == EBUSY) {
      if (!rpc_timeout_ms(deadline_ns, 1)) return EIO;
      nanosleep(&(struct timespec){0, 1000000}, NULL);
   }
   return error;
}
static int rpc_until(struct pie_gpu *gpu, struct gpud_gpu_call *call, mach_port_t surface,
                     const mach_port_t *inputs, const mach_port_t *outputs,
                     struct gpud_gpu_result_data *reply, uint64_t deadline_ns)
{
   int error = pie_gpu_lock_until(&gpu->rpc_lock, deadline_ns);
   if (error) return error;
   error = atomic_load(&gpu->error);
   if (!error && atomic_load(&gpu->closing) && call->opcode != GPUD_GPU_CLOSE)
      error = ENODEV;
   if (error) { pthread_mutex_unlock(&gpu->rpc_lock); return error; }
   union {
      struct gpud_gpu_request request;
      struct gpud_gpu_reply reply;
      unsigned char bytes[sizeof(struct gpud_gpu_request) + sizeof(mach_msg_max_trailer_t)];
   } message = {0};
   struct gpud_gpu_request *request = &message.request;
   bool global = call->opcode == GPUD_GPU_HELLO || call->opcode == GPUD_GPU_STATS || call->opcode == GPUD_GPU_GET_BACKEND || call->opcode == GPUD_GPU_GET_MEMORY_LIMITS;
   request->header = (mach_msg_header_t){
      .msgh_bits = MACH_MSGH_BITS_COMPLEX | MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE),
      .msgh_size = sizeof(*request), .msgh_remote_port = gpu->server,
      .msgh_local_port = gpu->reply, .msgh_id = GPUD_GPU_REQUEST_ID,
   };
   request->body.msgh_descriptor_count = GPUD_GPU_PORTS;
   request->version = GPUD_GPU_VERSION;
   request->call = *call;
   request->call.session = global || call->opcode == GPUD_GPU_OPEN ? 0 : gpu->session;
   request->call.request_id = ++gpu->next_request;
   if (!request->call.request_id) { fatal(gpu,EOVERFLOW); pthread_mutex_unlock(&gpu->rpc_lock); return EOVERFLOW; }
   for (unsigned i=0;i<GPUD_GPU_PORTS;i++) request->ports[i]=(mach_msg_port_descriptor_t){.disposition=MACH_MSG_TYPE_COPY_SEND,.type=MACH_MSG_PORT_DESCRIPTOR};
   request->ports[0].name = global ? MACH_PORT_NULL : gpu->events;
   if (!global) request->ports[0].disposition = MACH_MSG_TYPE_MAKE_SEND;
   request->ports[1].name = surface;
   for (unsigned i=0;i<call->in_fence_count;i++) request->ports[GPUD_GPU_IN_PORT+i].name=inputs[i];
   for (unsigned i=0;i<call->out_fence_count;i++) request->ports[GPUD_GPU_OUT_PORT+i].name=outputs[i];
   uint64_t sequence = request->call.request_id;
   unsigned send_ms = rpc_timeout_ms(deadline_ns, 20000);
   if (!send_ms) { pthread_mutex_unlock(&gpu->rpc_lock); return EIO; }
   kern_return_t result = mach_msg(&request->header, MACH_SEND_MSG | MACH_SEND_TIMEOUT,
                                   sizeof(*request), 0, MACH_PORT_NULL, send_ms, MACH_PORT_NULL);
   if (result) {
      mach_msg_return_t base = result & ~MACH_MSG_MASK;
      if (base >= MACH_SEND_IN_PROGRESS && base < MACH_RCV_IN_PROGRESS) {
         if (MACH_MSGH_BITS_LOCAL(request->header.msgh_bits) == MACH_MSG_TYPE_PORT_SEND_ONCE &&
             MACH_PORT_VALID(request->header.msgh_local_port))
            mach_port_deallocate(mach_task_self(), request->header.msgh_local_port);
         mach_msg_destroy(&request->header);
      }
      fatal(gpu, EIO);
      pthread_mutex_unlock(&gpu->rpc_lock);
      return EIO;
   }
   uint64_t remaining = 20000;
   if (call->opcode == GPUD_GPU_WAIT_BO) {
      uint64_t ns = call->args.wait.timeout_ns;
      remaining = ns == UINT64_MAX ? UINT64_MAX : ns / 1000000 + 20001;
   }
   for (;;) {
      error = atomic_load(&gpu->error);
      if (error) { pthread_mutex_unlock(&gpu->rpc_lock); return error; }
      unsigned receive_ms = rpc_timeout_ms(deadline_ns, 100);
      if (!receive_ms) { result = MACH_RCV_TIMED_OUT; break; }
      result = mach_msg(&message.reply.header, CLIENT_DEATH_RECEIVE,
                        0, sizeof(message), gpu->reply, receive_ms, MACH_PORT_NULL);
      if (result != MACH_RCV_TIMED_OUT) break;
      if (remaining != UINT64_MAX) {
         if (remaining <= receive_ms) break;
         remaining -= receive_ms;
      }
   }
   if (result) { fatal(gpu,EIO); pthread_mutex_unlock(&gpu->rpc_lock); return EIO; }
   struct gpud_gpu_reply *response=&message.reply;
   int notice=client_reply_notice(&response->header,sizeof(message));
   if (notice<0) { mach_msg_destroy(&response->header); fatal(gpu,EPROTO); pthread_mutex_unlock(&gpu->rpc_lock); return EPROTO; }
   if (notice) { session_lost(gpu); pthread_mutex_unlock(&gpu->rpc_lock); return ENODEV; }
   if (PIE_PROTOCOL_CHECK(response->header.msgh_bits&MACH_MSGH_BITS_COMPLEX,==,0)||
       PIE_PROTOCOL_CHECK(response->header.msgh_id,==,GPUD_GPU_REPLY_ID)||
       PIE_PROTOCOL_CHECK(response->header.msgh_size,==,sizeof(*response))||
       PIE_PROTOCOL_CHECK(response->version,==,GPUD_GPU_VERSION)||PIE_PROTOCOL_CHECK(response->opcode,==,call->opcode)||
       PIE_PROTOCOL_CHECK(response->data.request_id,==,sequence)||
       PIE_PROTOCOL_CHECK(response->data.server_version,==,GPUD_GPU_VERSION)||
       PIE_PROTOCOL_CHECK(response->data.reserved,==,0)||
       (global&&PIE_PROTOCOL_CHECK(response->data.session,==,0))||
       (!global&&call->opcode!=GPUD_GPU_OPEN&&PIE_PROTOCOL_CHECK(response->data.session,==,gpu->session))) {
      mach_msg_destroy(&response->header); fatal(gpu,EPROTO); pthread_mutex_unlock(&gpu->rpc_lock); return EPROTO;
   }
   if (reply) *reply=response->data;
   error=native_error(response->data.result);
   if(error==EACCES&&!global&&call->opcode!=GPUD_GPU_OPEN){
      if(!atomic_load(&gpu->error))fprintf(stderr,"Mesa PIE: GPU service does not know session %llu; device lost\n",(unsigned long long)gpu->session);
      error=ENODEV;
   }
   if(error==EIO||error==ENODEV||error==EFAULT||error==ECANCELED)fatal(gpu,error);
   pthread_mutex_unlock(&gpu->rpc_lock);
   return error;
}
static int rpc(struct pie_gpu *gpu, struct gpud_gpu_call *call, mach_port_t surface,
               const mach_port_t *inputs, const mach_port_t *outputs,
               struct gpud_gpu_result_data *reply)
{
   return rpc_until(gpu, call, surface, inputs, outputs, reply, 0);
}
static int validate_memory_limits(uint64_t capabilities,const struct gpud_gpu_result_data *reply,
                                  struct gpud_gpu_memory_limits *limits)
{
   if(!(capabilities&GPUD_GPU_CAP_MEMORY_LIMITS))return ENOTSUP;
   if(!reply||!limits)return EINVAL;
   const struct gpud_gpu_memory_limits *policy=&reply->args.memory_limits;
   if(PIE_PROTOCOL_CHECK(reply->capabilities&GPUD_GPU_CAP_MEMORY_LIMITS,==,GPUD_GPU_CAP_MEMORY_LIMITS)||
      PIE_PROTOCOL_CHECK(reply->result,==,0)||PIE_PROTOCOL_CHECK(reply->reserved,==,0)||
      PIE_PROTOCOL_CHECK(reply->session,==,0)||PIE_PROTOCOL_CHECK(reply->handle,==,0)||
      PIE_PROTOCOL_CHECK(reply->cookie,==,0)||PIE_PROTOCOL_CHECK(reply->job,==,0)||
      PIE_PROTOCOL_CHECK(reply->address,==,0)||PIE_PROTOCOL_CHECK(reply->length,==,0)||
      PIE_PROTOCOL_CHECK(policy->version,==,GPUD_GPU_MEMORY_LIMITS_VERSION)||
      PIE_PROTOCOL_CHECK(policy->size,==,sizeof(*limits))||PIE_PROTOCOL_CHECK(policy->reserved,==,0)||
      PIE_PROTOCOL_CHECK(policy->client_class,==,GPUD_GPU_CLASS_DEFAULT)||
      PIE_PROTOCOL_CHECK(policy->allocation_bytes,>,0)||
      PIE_PROTOCOL_CHECK(policy->allocation_bytes,<=,policy->session_bytes)||
      PIE_PROTOCOL_CHECK(policy->session_bytes,<=,policy->shared_connection_bytes)||
      PIE_PROTOCOL_CHECK(policy->session_virtual_bytes,>,0)||
      PIE_PROTOCOL_CHECK(policy->max_bos,>,0)||PIE_PROTOCOL_CHECK(policy->max_bos,<=,GPUD_GPU_MAX_SESSION_BOS)||
      PIE_PROTOCOL_CHECK(policy->max_jobs,>,0)||PIE_PROTOCOL_CHECK(policy->max_jobs,<=,GPUD_GPU_MAX_JOBS)||
      PIE_PROTOCOL_CHECK(policy->max_sessions,>,0)||PIE_PROTOCOL_CHECK(policy->max_sessions,<=,GPUD_GPU_MAX_SESSIONS)||
      PIE_PROTOCOL_CHECK(policy->max_shared_objects,>,0)||
      PIE_PROTOCOL_CHECK(policy->live_objects,<=,policy->max_shared_objects)||
      PIE_PROTOCOL_CHECK(policy->available_bytes,<=,policy->shared_connection_bytes)||
      PIE_PROTOCOL_CHECK(policy->device_used_bytes,==,policy->shared_connection_bytes-policy->available_bytes)||
      PIE_PROTOCOL_CHECK(policy->display_reserve_bytes,<=,policy->device_total_bytes)||
      PIE_PROTOCOL_CHECK(policy->shared_connection_bytes,<=,policy->device_total_bytes-policy->display_reserve_bytes)||
      PIE_PROTOCOL_CHECK(policy->session_used_bytes,<=,policy->session_bytes)||
      PIE_PROTOCOL_CHECK(policy->session_reserved_bytes,<=,policy->session_virtual_bytes))return EPROTO;
   for(size_t i=sizeof(*limits);i<sizeof(reply->args);i++)if(PIE_PROTOCOL_CHECK(reply->args.bytes[i],==,0))return EPROTO;
   const unsigned char *stats=(const unsigned char *)&reply->stats;
   for(size_t i=0;i<sizeof(reply->stats);i++)if(PIE_PROTOCOL_CHECK(stats[i],==,0))return EPROTO;
   *limits=reply->args.memory_limits;return 0;
}
int pie_gpu_get_memory_limits_until(struct pie_gpu *gpu, struct gpud_gpu_memory_limits *limits,
                                    uint64_t deadline_ns)
{
   if(!gpu||!limits)return EINVAL;
   struct gpud_gpu_call call={.opcode=GPUD_GPU_GET_MEMORY_LIMITS};
   call.args.values[0]=GPUD_GPU_CLASS_DEFAULT;
   struct gpud_gpu_result_data reply={0};
   int error=rpc_until(gpu,&call,0,NULL,NULL,&reply,deadline_ns);
   if(!error)error=validate_memory_limits(gpu->capabilities,&reply,limits);
   if(error)fatal(gpu,error);
   return error;
}
int pie_gpu_get_memory_limits(struct pie_gpu *gpu,struct gpud_gpu_memory_limits *limits)
{
   return pie_gpu_get_memory_limits_until(gpu, limits, 0);
}
static int allocation_size(struct pie_gpu *gpu,uint64_t size,uint64_t *rounded)
{
   if(!gpu||!rounded||!size)return EINVAL;
   struct gpud_gpu_memory_limits limits;
   int error=pie_gpu_get_memory_limits(gpu,&limits);if(error)return error;
   uint64_t maximum=limits.allocation_bytes;
   if(!maximum||size>maximum||size>UINT64_MAX-16383)return E2BIG;
   uint64_t aligned=(size+16383)&~16383ULL;
   if(aligned>maximum)return E2BIG;
   *rounded=aligned;return 0;
}
int pie_gpu_open(uint32_t driver, struct pie_gpu **out)
{
#ifdef PIE_ADRENO
   if (!out || driver != GPUD_GPU_DRIVER_VENDOR) return EINVAL;
#else
   if (!out || (driver!=GPUD_GPU_DRIVER_V3D && driver!=GPUD_GPU_DRIVER_PANFROST)) return EINVAL;
#endif
   *out=NULL;
   struct pie_gpu *gpu=calloc(1,sizeof(*gpu)); if (!gpu) return ENOMEM;
   atomic_init(&gpu->stopping,false);atomic_init(&gpu->server_dead,false);atomic_init(&gpu->closing,false);atomic_init(&gpu->error,0);
   int error=pthread_mutex_init(&gpu->rpc_lock,NULL); if(error){free(gpu);return error;}
   error=pthread_mutex_init(&gpu->jobs_lock,NULL);if(error){pthread_mutex_destroy(&gpu->rpc_lock);free(gpu);return error;}
   error = pthread_cond_init(&gpu->job_done, NULL);
   if (error) {
      pthread_mutex_destroy(&gpu->jobs_lock);
      pthread_mutex_destroy(&gpu->rpc_lock);
      free(gpu);
      return error;
   }
   kern_return_t kr=bootstrap_look_up(bootstrap_port,GPUD_GPU_SERVICE,&gpu->server);
   if(!kr)kr=mach_port_allocate(mach_task_self(),MACH_PORT_RIGHT_RECEIVE,&gpu->reply);
   if(!kr)kr=mach_port_allocate(mach_task_self(),MACH_PORT_RIGHT_RECEIVE,&gpu->events);
   if(!kr){
      mach_port_limits_t limits={.mpl_qlimit=GPUD_GPU_MAX_JOBS};
      kr=mach_port_set_attributes(mach_task_self(),gpu->events,MACH_PORT_LIMITS_INFO,(mach_port_info_t)&limits,MACH_PORT_LIMITS_INFO_COUNT);
   }
   if(kr){error=ENODEV;goto fail;}
#ifdef PIE_ADRENO
   struct gpud_gpu_call call = {.opcode = GPUD_GPU_GET_BACKEND};
   struct gpud_gpu_result_data reply = {0};
   error = rpc(gpu, &call, 0, NULL, NULL, &reply);
   if (error) goto fail;
   gpu->backend = reply.args.backend;
   static const char name[] = "piegpu-adreno";
   if (!(reply.capabilities & GPUD_GPU_CAP_AVAILABLE) ||
       gpu->backend.driver != driver || memcmp(gpu->backend.name, name, sizeof(name))) {
      error = ENODEV;
      goto fail;
   }
   uint64_t wanted = 0;
#else
   struct gpud_gpu_call call={.opcode=GPUD_GPU_HELLO};struct gpud_gpu_result_data reply={0};
   error=rpc(gpu,&call,0,NULL,NULL,&reply);if(error)goto fail;
   uint64_t wanted=driver==GPUD_GPU_DRIVER_V3D?GPUD_GPU_CAP_V3D:GPUD_GPU_CAP_PANFROST;
#endif
   gpu->capabilities=reply.capabilities;
   if(!(gpu->capabilities&GPUD_GPU_CAP_MEMORY_LIMITS)){
      fprintf(stderr,"Mesa PIE: GPU memory limits capability missing\n");error=ENOTSUP;goto fail;
   }
   if((reply.capabilities&(GPUD_GPU_CAP_AVAILABLE|GPUD_GPU_CAP_TIMELINES|wanted))!=(GPUD_GPU_CAP_AVAILABLE|GPUD_GPU_CAP_TIMELINES|wanted)){error=ENODEV;goto fail;}
   error=pie_gpu_get_memory_limits(gpu,&gpu->memory_limits);
   if(error)goto fail;
   call=(struct gpud_gpu_call){.opcode=GPUD_GPU_OPEN};
   call.args.values[0]=GPUD_GPU_CLASS_DEFAULT;
   error=rpc(gpu,&call,0,NULL,NULL,&reply);if(error)goto fail;
   gpu->session=reply.session;if((error=PIE_PROTOCOL_CHECK(gpu->session,!=,0)))goto fail;
   error=client_watch_no_senders(gpu->events);if(error){error=EIO;goto fail;}
#ifdef PIE_ADRENO
   if (gpu->memory_limits.max_jobs > 8)
      gpu->memory_limits.max_jobs = 8;
#else
   call=(struct gpud_gpu_call){.opcode=GPUD_GPU_GET_BACKEND};
   error=rpc(gpu,&call,0,NULL,NULL,&reply);if(error)goto fail;
   gpu->backend=reply.args.backend;
   if(PIE_PROTOCOL_CHECK(gpu->backend.driver,==,driver)||
      PIE_PROTOCOL_CHECK(memchr(gpu->backend.name,0,sizeof(gpu->backend.name))!=NULL,==,true)){error=EPROTO;goto fail;}
#endif
   error=client_watch_dead(gpu->server,gpu->events);if(error){error=EIO;goto fail;}
   gpu->death_watched=true;
   error=pthread_create(&gpu->receiver,NULL,receive_events,gpu);if(error)goto fail;
   gpu->receiver_started=true;*out=gpu;return 0;
fail:
   pie_gpu_close(gpu);return error;
}
void pie_gpu_shutdown(struct pie_gpu *gpu)
{
   if (atomic_exchange(&gpu->closing, true)) return;
   if(gpu->session&&!atomic_load(&gpu->error)){
      struct gpud_gpu_call call={.opcode=GPUD_GPU_CLOSE};(void)rpc(gpu,&call,0,NULL,NULL,NULL);
   }
   fatal(gpu, ENODEV);
   atomic_store(&gpu->stopping,true);
   if(gpu->receiver_started)pthread_join(gpu->receiver,NULL);
   if(gpu->death_watched&&!atomic_load(&gpu->server_dead)){
      mach_port_t previous=MACH_PORT_NULL;
      mach_port_request_notification(mach_task_self(),gpu->server,MACH_NOTIFY_DEAD_NAME,0,
         MACH_PORT_NULL,MACH_MSG_TYPE_MAKE_SEND_ONCE,&previous);
      if(MACH_PORT_VALID(previous))mach_port_deallocate(mach_task_self(),previous);
   }
}
void pie_gpu_close(struct pie_gpu *gpu)
{
   if (!gpu) return;
   pie_gpu_shutdown(gpu);
   if(MACH_PORT_VALID(gpu->events))client_drain_notifications(gpu->events);
   if(MACH_PORT_VALID(gpu->events))mach_port_mod_refs(mach_task_self(),gpu->events,MACH_PORT_RIGHT_RECEIVE,-1);
   if(MACH_PORT_VALID(gpu->reply))mach_port_mod_refs(mach_task_self(),gpu->reply,MACH_PORT_RIGHT_RECEIVE,-1);
   if(MACH_PORT_VALID(gpu->server))mach_port_deallocate(mach_task_self(),gpu->server);
   pthread_cond_destroy(&gpu->job_done);
   pthread_mutex_destroy(&gpu->jobs_lock);pthread_mutex_destroy(&gpu->rpc_lock);free(gpu);
}
const struct gpud_gpu_backend_info *pie_gpu_backend(struct pie_gpu *gpu){return &gpu->backend;}
uint64_t pie_gpu_capabilities(struct pie_gpu *gpu){return gpu->capabilities;}
const struct gpud_gpu_memory_limits *pie_gpu_memory_limits(struct pie_gpu *gpu){return gpu?&gpu->memory_limits:NULL;}
int pie_gpu_error(struct pie_gpu *gpu){return atomic_load(&gpu->error);}
uint64_t pie_gpu_completed(struct pie_gpu *gpu){return atomic_load(&gpu->completed);}
int pie_gpu_submit_result(struct pie_gpu *gpu,int error)
{
   if(gpu&&error)fatal(gpu,error);
   return error;
}
int pie_gpu_point_status(struct pie_gpu *gpu, const struct pie_gpu_point *point, bool pending)
{
   kern_return_t result = IOSurfaceTimelineWait(point->timeline, point->value,
                                                pending ? kIOSurfaceTimelineWaitPending : 0, 0);
   if (result == KERN_SUCCESS)
      return 0;
   if (result == kIOReturnTimeout)
      return EAGAIN;
   int error = result == kIOReturnAborted ? ECANCELED : EIO;
   fatal(gpu, error);
   return error;
}
int pie_gpu_wait_job(struct pie_gpu *gpu, uint64_t job, uint64_t timeout_ns)
{
   pthread_mutex_lock(&gpu->jobs_lock);
   int error = pie_gpu_error(gpu);
   for (unsigned i = 0; !error && i < GPUD_GPU_MAX_JOBS; i++) {
      if (gpu->jobs[i].job != job) continue;
      struct timespec start;
      if (clock_gettime(CLOCK_MONOTONIC, &start)) {
         error = EIO;
         break;
      }
      if (timeout_ns > 10000000) timeout_ns = 10000000;
      uint64_t elapsed = 0;
      gpu->job_waiters++;
      while (elapsed < timeout_ns && gpu->jobs[i].job == job && !gpu->jobs[i].complete) {
         struct timespec delay = {0, (long)(timeout_ns - elapsed)};
         int result = pthread_cond_timedwait_relative_np(&gpu->job_done, &gpu->jobs_lock, &delay);
         error = pie_gpu_error(gpu);
         if (error || result == ETIMEDOUT) break;
         if (result) { error = result; break; }
         struct timespec now;
         if (clock_gettime(CLOCK_MONOTONIC, &now)) { error = EIO; break; }
         elapsed = (uint64_t)(now.tv_sec - start.tv_sec) * 1000000000 + now.tv_nsec - start.tv_nsec;
      }
      gpu->job_waiters--;
      break;
   }
   pthread_mutex_unlock(&gpu->jobs_lock);
   return error;
}
int pie_gpu_job_status(struct pie_gpu *gpu,uint64_t job)
{
   pthread_mutex_lock(&gpu->jobs_lock);
   int error = pie_gpu_error(gpu);
   if (!error && job) {
      error = job <= gpu->highest_job ? 0 : EINVAL;
      for (unsigned i = 0; i < GPUD_GPU_MAX_JOBS; i++) {
         if (gpu->jobs[i].job == job) {
            error = gpu->jobs[i].complete ? 0 : EAGAIN;
            break;
         }
      }
   }
   pthread_mutex_unlock(&gpu->jobs_lock);return error;
}
int pie_gpu_call_until(struct pie_gpu *gpu, struct gpud_gpu_call *call,
                       struct gpud_gpu_result_data *reply, uint64_t deadline_ns)
{
   if(!gpu||!call||call->bo_count>GPUD_GPU_MAX_BOS||call->blob_size>GPUD_GPU_MAX_BLOB||call->in_fence_count||call->out_fence_count)return EINVAL;
   return rpc_until(gpu, call, 0, NULL, NULL, reply, deadline_ns);
}
int pie_gpu_call(struct pie_gpu *gpu,struct gpud_gpu_call *call,struct gpud_gpu_result_data *reply)
{
   return pie_gpu_call_until(gpu, call, reply, 0);
}
static int bo_import(struct pie_gpu *gpu,IOSurfaceRef surface,struct pie_gpu_bo *bo,bool executable)
{
   if(!gpu||!surface||!bo)return EINVAL;
   if(executable&&gpu->backend.driver!=GPUD_GPU_DRIVER_PANFROST)return ENOTSUP;
   if(executable&&!(gpu->capabilities&GPUD_GPU_CAP_EXECUTABLE_IMPORTS))return ENOTSUP;
   memset(bo,0,sizeof(*bo));uint64_t size=IOSurfaceGetAllocSize(surface);
   if(!size||(size&16383))return EINVAL;
   int error=pie_gpu_import_size(size,executable);if(error)return error;
   struct gpud_gpu_memory_limits limits;
   error=pie_gpu_get_memory_limits(gpu,&limits);if(error)return error;
   if(size>limits.allocation_bytes)return E2BIG;
   mach_port_t port=IOSurfaceCreateMachPort(surface);if(!MACH_PORT_VALID(port))return ENOMEM;
   struct gpud_gpu_call call={.opcode=GPUD_GPU_IMPORT_SURFACE};call.args.values[0]=executable?GPUD_GPU_IMPORT_EXECUTABLE:0;struct gpud_gpu_result_data reply={0};
   error=rpc(gpu,&call,port,NULL,NULL,&reply);
   error=pie_gpu_memory_refused("import",size,error,atomic_load(&gpu->error));
   if(!error&&(PIE_PROTOCOL_CHECK(reply.handle,!=,0)||PIE_PROTOCOL_CHECK(reply.length,==,size)))error=EPROTO;
   if(!error&&pie_gpu_import_address(size,reply.address,executable))error=EPROTO;
   if(!error&&gpu->backend.driver==GPUD_GPU_DRIVER_V3D&&
      PIE_PROTOCOL_CHECK(reply.address+size,<=,1ULL<<32))error=EPROTO;
   if(error==EPROTO)fatal(gpu,error);
   if(error){mach_port_deallocate(mach_task_self(),port);return error;}
   bo->surface=(IOSurfaceRef)CFRetain(surface);bo->port=port;bo->handle=reply.handle;bo->address=reply.address;bo->size=size;return 0;
}
int pie_gpu_bo_import(struct pie_gpu *gpu,IOSurfaceRef surface,struct pie_gpu_bo *bo) { return bo_import(gpu,surface,bo,false); }
int pie_gpu_bo_create_flags(struct pie_gpu *gpu,uint64_t size,struct pie_gpu_bo *bo,bool executable)
{
   if(!bo)return EINVAL;
   uint64_t aligned;int error=allocation_size(gpu,size,&aligned);if(error)return error;
   size=aligned;
   error=pie_gpu_import_size(size,executable);if(error)return error;
   if(executable&&gpu->backend.driver!=GPUD_GPU_DRIVER_PANFROST)return ENOTSUP;
   CFMutableDictionaryRef props=CFDictionaryCreateMutable(NULL,0,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
   if(!props)return ENOMEM;
   const CFStringRef keys[]={kIOSurfaceAllocSize,kIOSurfaceWidth,kIOSurfaceHeight,kIOSurfaceBytesPerRow,kIOSurfaceBytesPerElement,CFSTR("IOSurfaceCacheMode")};
   const int64_t row=size>(64ULL<<20)?16384:4096;
   const int64_t values[]={(int64_t)size,row/4,(int64_t)size/row,row,4,4};
   for(unsigned i=0;i<sizeof(keys)/sizeof(keys[0]);i++){
      CFNumberRef number=CFNumberCreate(NULL,kCFNumberSInt64Type,&values[i]);
      if(!number){CFRelease(props);return ENOMEM;}CFDictionarySetValue(props,keys[i],number);CFRelease(number);
   }
   IOSurfaceRef surface=IOSurfaceCreate(props);CFRelease(props);if(!surface)return ENOMEM;
   error = IOSurfaceGetBaseAddress(surface) ? bo_import(gpu, surface, bo, executable) : EINVAL;
   CFRelease(surface);
   return error;
}
int pie_gpu_bo_create(struct pie_gpu *gpu,uint64_t size,struct pie_gpu_bo *bo) { return pie_gpu_bo_create_flags(gpu,size,bo,false); }
int pie_gpu_bo_create_heap(struct pie_gpu *gpu,uint64_t size,struct pie_gpu_bo *bo)
{
   if(!gpu||!bo||!size)return EINVAL;
   struct gpud_gpu_memory_limits limits;
   int error=pie_gpu_get_memory_limits(gpu,&limits);if(error)return error;
   if(size>limits.session_virtual_bytes)return E2BIG;
   if(!(gpu->capabilities&GPUD_GPU_CAP_PRIVATE_HEAPS))return ENOTSUP;
   struct gpud_gpu_call call={.opcode=GPUD_GPU_PANFROST_CREATE_HEAP};
   call.args.heap.virtual_size=size;call.args.heap.flags=GPUD_GPU_HEAP_NOEXEC|GPUD_GPU_HEAP_ALLOC_ON_FAULT;
   struct gpud_gpu_result_data reply={0};error=pie_gpu_call(gpu,&call,&reply);
   error=pie_gpu_memory_refused("heap",size,error,atomic_load(&gpu->error));if(error)return error;
   if(PIE_PROTOCOL_CHECK(reply.handle,!=,0)||PIE_PROTOCOL_CHECK(reply.address,!=,0)||
      PIE_PROTOCOL_CHECK(reply.address&4095,==,0)||PIE_PROTOCOL_CHECK(reply.length,>=,size)||
      PIE_PROTOCOL_CHECK(reply.length,<=,limits.session_virtual_bytes)||
      PIE_PROTOCOL_CHECK(reply.length&((1ULL<<21)-1),==,0)||
      PIE_PROTOCOL_CHECK(reply.address,<=,UINT64_MAX-reply.length))return EPROTO;
   *bo=(struct pie_gpu_bo){.handle=reply.handle,.address=reply.address,.size=reply.length};return 0;
}
#ifdef PIE_ADRENO
int pie_gpu_bo_release(struct pie_gpu *gpu, struct pie_gpu_bo *bo)
{
   return pie_gpu_bo_release_until(gpu, bo, 0);
}
int pie_gpu_bo_release_until(struct pie_gpu *gpu, struct pie_gpu_bo *bo, uint64_t deadline_ns)
#else
int pie_gpu_bo_release(struct pie_gpu *gpu,struct pie_gpu_bo *bo)
#endif
{
   if(!bo||!bo->handle)return EINVAL;
   struct gpud_gpu_call call={.opcode=GPUD_GPU_RELEASE_BO};call.args.wait.handle=bo->handle;
#ifdef PIE_ADRENO
   int error = pie_gpu_call_until(gpu, &call, NULL, deadline_ns);
#else
   int error=pie_gpu_call(gpu,&call,NULL);
#endif
   if(error)return error;
   if(bo->port)mach_port_deallocate(mach_task_self(),bo->port);if(bo->surface)CFRelease(bo->surface);memset(bo,0,sizeof(*bo));return 0;
}
void *pie_gpu_bo_map(struct pie_gpu_bo *bo){return bo->surface?IOSurfaceGetBaseAddress(bo->surface):NULL;}
void pie_gpu_cpu_barrier(void){
#if defined(__aarch64__)
   __asm__ volatile("dsb sy" ::: "memory");
#else
   atomic_thread_fence(memory_order_seq_cst);
#endif
}
int pie_gpu_bo_cpu_begin(struct pie_gpu_bo *bo){if(!bo->surface)return ENOTSUP;int error=IOSurfaceLock(bo->surface,0,NULL)==KERN_SUCCESS?0:EIO;pie_gpu_cpu_barrier();return error;}
int pie_gpu_bo_cpu_end(struct pie_gpu_bo *bo){if(!bo->surface)return ENOTSUP;pie_gpu_cpu_barrier();return IOSurfaceUnlock(bo->surface,0,NULL)==KERN_SUCCESS?0:EIO;}
int pie_gpu_bo_wait(struct pie_gpu *gpu,uint32_t handle,uint64_t timeout)
{
   struct gpud_gpu_call call={.opcode=GPUD_GPU_WAIT_BO};call.args.wait.handle=handle;call.args.wait.timeout_ns=timeout;
   return pie_gpu_call(gpu,&call,NULL);
}
int pie_gpu_submit(struct pie_gpu *gpu, struct gpud_gpu_call *call,
                   const struct pie_gpu_point *inputs, uint32_t input_count,
                   const struct pie_gpu_point *outputs, uint32_t output_count,
                   uint64_t *job, uint64_t deadline_ns)
{
   if (!gpu || output_count > GPUD_GPU_MAX_FENCES || (output_count && !outputs))
      return EINVAL;
   mach_port_t in[GPUD_GPU_MAX_FENCES]={0},out[GPUD_GPU_MAX_FENCES]={0};int error=0;
   if (!call || input_count > GPUD_GPU_MAX_FENCES || (input_count && !inputs) ||
       call->bo_count > GPUD_GPU_MAX_BOS || call->blob_size > GPUD_GPU_MAX_BLOB) {
      error = EINVAL;
      goto done;
   }
   call->in_fence_count=input_count;call->out_fence_count=output_count;
   memset(call->in_values,0,sizeof(call->in_values));memset(call->out_values,0,sizeof(call->out_values));
   for(unsigned i=0;i<input_count;i++){
      if(!inputs[i].timeline||!inputs[i].value){error=EINVAL;goto done;}
      in[i]=IOSurfaceTimelineCreateMachPort(inputs[i].timeline);call->in_values[i]=inputs[i].value;
      if(!MACH_PORT_VALID(in[i])){error=ENOMEM;goto done;}
   }
   for(unsigned i=0;i<output_count;i++){
      if(!outputs[i].timeline||!outputs[i].value){error=EINVAL;goto done;}
      out[i]=IOSurfaceTimelineCreateMachPort(outputs[i].timeline);call->out_values[i]=outputs[i].value;
      if(!MACH_PORT_VALID(out[i])){error=ENOMEM;goto done;}
   }
   error = pie_gpu_lock_until(&gpu->rpc_lock, deadline_ns);
   if (error) goto done;
   call->cookie = ++gpu->next_request;
   pthread_mutex_unlock(&gpu->rpc_lock);
   if(!call->cookie){error=EOVERFLOW;goto done;}
   unsigned slot=GPUD_GPU_MAX_JOBS;
   pthread_mutex_lock(&gpu->jobs_lock);
   for(unsigned i=0;i<GPUD_GPU_MAX_JOBS;i++)if(!gpu->jobs[i].cookie||(gpu->jobs[i].complete&&gpu->jobs[i].acknowledged)){slot=i;break;}
   if(slot<GPUD_GPU_MAX_JOBS){memset(&gpu->jobs[slot],0,sizeof(gpu->jobs[slot]));gpu->jobs[slot].cookie=call->cookie;}
   pthread_mutex_unlock(&gpu->jobs_lock);
   if(slot==GPUD_GPU_MAX_JOBS){error=EBUSY;goto done;}
   PIE_SYNC_OBSERVE(PIE_OBSERVE_SUBMIT_COOKIE,.context=gpu->session,.object=slot,.flags=call->opcode,
      .cookie=call->cookie,.value=input_count,.observed=output_count);
   if(pie_sync_observe_enabled()){
      for(unsigned i=0;i<input_count;i++)
         PIE_SYNC_OBSERVE(PIE_OBSERVE_SUBMIT_INPUT,.context=gpu->session,.object=slot,.flags=i,
            .value=inputs[i].value,.extra=IOSurfaceTimelineGetID(inputs[i].timeline),
            .job=inputs[i].job,.cookie=call->cookie);
      for(unsigned i=0;i<output_count;i++)
         PIE_SYNC_OBSERVE(PIE_OBSERVE_SUBMIT_OUTPUT,.context=gpu->session,.object=slot,.flags=i,
            .value=outputs[i].value,.extra=IOSurfaceTimelineGetID(outputs[i].timeline),
            .job=outputs[i].job,.cookie=call->cookie);
   }
   struct gpud_gpu_result_data reply = {0};
   error = rpc_until(gpu, call, 0, in, out, &reply, deadline_ns);
   if (reply.result && reply.result != GPUD_GPU_NOSPC)
      fprintf(stderr, "Mesa PIE: GPU submit opcode=%u request=%llu cookie=%llu result=%u errno=%d\n",
              call->opcode, (unsigned long long)reply.request_id,
              (unsigned long long)call->cookie, reply.result, error);
   if(!error&&(PIE_PROTOCOL_CHECK(reply.job,!=,0)||PIE_PROTOCOL_CHECK(reply.cookie,==,call->cookie)))error=EPROTO;
   bool observed_complete=false,observed_acknowledged=false;
   pthread_mutex_lock(&gpu->jobs_lock);
   if(pie_sync_observe_enabled())observed_complete=gpu->jobs[slot].complete;
   if(error)memset(&gpu->jobs[slot],0,sizeof(gpu->jobs[slot]));
   else{
      if(gpu->jobs[slot].job&&PIE_PROTOCOL_CHECK(reply.job,==,gpu->jobs[slot].job)){fatal_locked(gpu,EPROTO);error=EPROTO;}
      gpu->jobs[slot].job=reply.job;gpu->jobs[slot].acknowledged=true;
      if(gpu->highest_job<reply.job)gpu->highest_job=reply.job;
   }
   if(pie_sync_observe_enabled())observed_acknowledged=gpu->jobs[slot].acknowledged;
   pthread_mutex_unlock(&gpu->jobs_lock);
   PIE_SYNC_OBSERVE(PIE_OBSERVE_SUBMIT_REPLY,.context=gpu->session,.object=slot,.flags=call->opcode,
      .observed=observed_complete,.extra=observed_acknowledged,.job=reply.job,.cookie=call->cookie,.result=error);
   if(!error&&job)*job=reply.job;
done:
   if (error) {
      for (unsigned i = 0; i < output_count; i++) {
         if (outputs[i].timeline && IOSurfaceTimelineFail(outputs[i].timeline, outputs[i].value))
            fatal(gpu, EIO);
      }
   }
   for(unsigned i=0;i<GPUD_GPU_MAX_FENCES;i++){if(MACH_PORT_VALID(in[i]))mach_port_deallocate(mach_task_self(),in[i]);if(MACH_PORT_VALID(out[i]))mach_port_deallocate(mach_task_self(),out[i]);}
   return error;
}
