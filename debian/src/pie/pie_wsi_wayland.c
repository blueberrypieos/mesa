/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
/* Modified 2026-12-30: Check the next scan-out choice and limit retries after a resize. */

#include "pie_wsi.h"
#include "pie_wsi_feedback.h"
#include <vulkan/vulkan_pie.h>
#include "pie_drm.h"
#include "pie_protocol.h"
#include "pie_vk_sync.h"

#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mach/mach.h>
#include <mach/notify.h>
#include <servers/bootstrap.h>
#include <IOSurface/IOSurfacePIE.h>
#include <IOSurface/IOSurfaceTimeline.h>
#include <wayland-client.h>

#include "pie-iosurface-v1-client-protocol.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/log.h"
#include "util/os_time.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "vk_semaphore.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

#define PIE_MAX_IMAGES 8U
#define PIE_MAILBOX_IMAGES 4U
#define PIE_HIDDEN_AFTER_NS 1000000000ULL
#define PIE_HIDDEN_WAIT_NS 100000000ULL
#define PIE_HIDDEN_ASK_NS 10000000000ULL
#define PIE_HIDDEN_ASK_MAX_NS 60000000000ULL
#define PIE_FORMAT_XRGB 1U
#define PIE_FORMAT_ARGB 2U
#define PIE_REGISTER_ID 0x77796e01
#define PIE_REGISTER_SURFACE 1U
#define PIE_REGISTER_TIMELINE 2U

struct pie_chain;

struct pie_surface {
   VkIcdSurfaceWayland base;
   pthread_mutex_t lock;
   struct wl_event_queue *queue;
   struct wl_display *display_wrapper;
   struct wl_surface *surface_wrapper;
   struct wl_registry *registry;
   struct pie_iosurface_manager_v1 *manager;
   struct pie_iosurface_surface_v1 *sync;
   struct pie_iosurface_feedback_v1 *feedback;
   struct wl_list chains;
   char *service_name;
   mach_port_t service;
   uint32_t manager_name;
   uint32_t formats;
   struct pie_wsi_pairs pairs;
   struct pie_wsi_feedback feedback_state;
   struct pie_wsi_scanout_retry scanout_retry;
   bool done, lost;
};

struct pie_image {
   struct wsi_image base;
   IOSurfaceRef surface;
   VkSemaphore acquire, release;
   struct pie_iosurface_timeline_v1 *wl_acquire, *wl_release;
   struct wl_buffer *buffer;
   uint64_t release_point;
   bool valid, held, queued;
};

struct pie_present {
   VkFence fence;
   uint64_t id, point, callback;
   uint32_t index;
};

struct pie_chain {
   struct wsi_swapchain base;
   struct pie_surface *surface;
   struct wl_list link;
   pthread_t thread;
   pthread_cond_t work, idle;
   struct pie_present presents[PIE_MAX_IMAGES];
   uint32_t head, count;
   VkResult status;
   struct wl_event_queue *queue;
   struct wl_surface *surface_wrapper;
   struct pie_iosurface_surface_v1 *sync_wrapper;
   struct wl_callback *frame;
   uint64_t callback, frame_ready, ask_after;
   struct pie_image *images, *shown;
   VkSubresourceLayout plane;
   VkImageDrmFormatModifierExplicitCreateInfoEXT layout;
   VkImageDrmFormatModifierListCreateInfoEXT modifiers;
   struct pie_wsi_pair pair;
   uint64_t scanout_bytes, scanout_modifier, check_at, check_bytes;
   uint32_t next_image;
   bool linear, tiled, linear_fallback, retired, presenting, hidden, fits;
};

static uint32_t
format_bit(uint32_t format)
{
   if (format == DRM_FORMAT_XRGB8888)
      return PIE_FORMAT_XRGB;
   if (format == DRM_FORMAT_ARGB8888)
      return PIE_FORMAT_ARGB;
   return 0;
}

static struct pie_surface *
to_surface(VkIcdSurfaceBase *base)
{
   return (struct pie_surface *)base;
}

static bool
modifier_known(uint64_t modifier)
{
   return modifier == DRM_FORMAT_MOD_LINEAR || modifier == DRM_FORMAT_MOD_BROADCOM_UIF;
}

static struct pie_wsi_pair
surface_choose(struct pie_surface *surface, uint32_t format,
               bool scanout, bool linear, bool tiled)
{
   const struct pie_wsi_pair *pair =
      pie_wsi_pairs_choose(&surface->feedback_state.current, format, scanout, linear, tiled);
   if (!pair)
      pair = pie_wsi_pairs_choose(&surface->pairs, format, scanout, linear, tiled);
   return pair ? *pair : (struct pie_wsi_pair) {
      .format = format,
      .modifier = linear ? DRM_FORMAT_MOD_LINEAR : DRM_FORMAT_MOD_BROADCOM_UIF,
   };
}

static struct pie_wsi_pool
scanout_pool(uint64_t now)
{
   static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
   static struct pie_wsi_pool pool;

   pthread_mutex_lock(&lock);
   if (now >= pool.next) {
      pool.known = IOSurfacePIEGetDisplayMemory(&pool.free_bytes, &pool.largest);
      pool.next = pie_wsi_scanout_deadline(os_time_get_nano(), PIE_WSI_SCANOUT_RETRY_NS);
   }
   struct pie_wsi_pool result = pool;
   pthread_mutex_unlock(&lock);
   return result;
}

static bool
scanout_available(struct pie_wsi_scanout_retry *retry, uint64_t now)
{
   if (retry->failures <= PIE_WSI_SCANOUT_RETRIES)
      return true;
   if (now < retry->earliest)
      return false;
   if (!scanout_pool(now).known) {
      retry->earliest = pie_wsi_scanout_deadline(os_time_get_nano(), PIE_WSI_SCANOUT_MAX_NS);
      return false;
   }
   retry->pool_seen = true;
   retry->failures = PIE_WSI_SCANOUT_RETRIES;
   retry->retry_at = now;
   return true;
}

static bool
scanout_fits(struct pie_chain *chain, const struct pie_wsi_pair *pair, uint64_t now)
{
   struct pie_wsi_scanout_retry *retry = &chain->surface->scanout_retry;
   if (!retry->failures && !retry->pool_seen)
      return true;
   if (now < retry->earliest || !scanout_available(retry, now))
      return false;

   uint64_t bytes = pair->modifier == chain->scanout_modifier ? chain->scanout_bytes : 0;
   bool changed = retry->pair.format != pair->format || retry->pair.modifier != pair->modifier ||
                  (bytes && retry->bytes != bytes) || retry->count != chain->base.image_count;
   if (!pie_wsi_scanout_retry_allowed(retry, now) && !(changed && retry->pool_seen))
      return false;
   if (now < chain->check_at && bytes == chain->check_bytes)
      return chain->fits;

   const struct pie_wsi_pool pool = scanout_pool(now);
   retry->pool_seen |= pool.known;
   if (chain->pair.scanout && changed && retry->pool_seen)
      retry->failures = 0;
   chain->check_at = pool.next;
   chain->check_bytes = bytes;
   if (!bytes)
      bytes = PIE_WSI_IMAGE_ALIGNMENT;
   const uint64_t largest = pool.largest;
   chain->fits = !pool.known || (largest >= bytes && largest <= pool.free_bytes &&
      largest / bytes + (pool.free_bytes - largest) / bytes >= chain->base.image_count);
   return chain->fits;
}

static bool
chain_differs(struct pie_chain *chain, uint64_t now)
{
   const uint32_t format = chain->pair.format;
   struct pie_wsi_pair pair = surface_choose(chain->surface, format, true,
                                             chain->linear, chain->tiled);
   if (!pair.scanout && chain->linear_fallback)
      pair = surface_choose(chain->surface, format, true, true, false);
   if (pair.scanout && !scanout_fits(chain, &pair, now))
      pair = surface_choose(chain->surface, format, false, chain->linear, chain->tiled);
   if (!pair.scanout && chain->linear_fallback)
      pair.modifier = DRM_FORMAT_MOD_LINEAR;
   return pair.scanout != chain->pair.scanout || pair.modifier != chain->pair.modifier;
}

static void
manager_rendezvous(void *data, struct pie_iosurface_manager_v1 *manager,
                    const char *name)
{
   struct pie_surface *surface = data;
   free(surface->service_name);
   surface->service_name = strdup(name);
}

static void
manager_format(void *data, struct pie_iosurface_manager_v1 *manager,
                uint32_t format)
{
}

static void
manager_modifier(void *data, struct pie_iosurface_manager_v1 *manager,
                  uint32_t format, uint32_t hi, uint32_t lo)
{
   struct pie_surface *surface = data;
   uint64_t modifier = (uint64_t)hi << 32 | lo;
   if (!format_bit(format) || !modifier_known(modifier))
      return;
   if (modifier == DRM_FORMAT_MOD_LINEAR)
      surface->formats |= format_bit(format);
   pie_wsi_pairs_add(&surface->pairs, format, modifier);
}

static void
manager_done(void *data, struct pie_iosurface_manager_v1 *manager)
{
   struct pie_surface *surface = data;
   surface->done = true;
}

static const struct pie_iosurface_manager_v1_listener manager_listener = {
   .rendezvous = manager_rendezvous,
   .format = manager_format,
   .done = manager_done,
   .modifier = manager_modifier,
};

static void
registry_global(void *data, struct wl_registry *registry, uint32_t name,
                  const char *interface, uint32_t version)
{
   struct pie_surface *surface = data;
   if (!strcmp(interface, pie_iosurface_manager_v1_interface.name) &&
       !surface->manager) {
      surface->manager = wl_registry_bind(registry, name,
         &pie_iosurface_manager_v1_interface, MIN2(version, 1));
      if (!surface->manager) {
         surface->lost = true;
         return;
      }
      surface->manager_name = name;
      pie_iosurface_manager_v1_add_listener(surface->manager,
                                               &manager_listener, surface);
   }
}

static void
registry_remove(void *data, struct wl_registry *registry, uint32_t name)
{
   struct pie_surface *surface = data;
   if (surface->manager_name == name)
      surface->lost = true;
}

static const struct wl_registry_listener registry_listener = {
   .global = registry_global,
   .global_remove = registry_remove,
};

static void
feedback_modifier(void *data, struct pie_iosurface_feedback_v1 *feedback,
                    uint32_t format, uint32_t hi, uint32_t lo)
{
   struct pie_surface *surface = data;
   uint64_t modifier = (uint64_t)hi << 32 | lo;
   const struct pie_wsi_pair pair = { .format = format, .modifier = modifier };
   if (format_bit(format) && modifier_known(modifier) &&
       pie_wsi_pairs_contain(&surface->pairs, surface->pairs.count, &pair))
      pie_wsi_pairs_add(&surface->feedback_state.pending, format, modifier);
}

static void
feedback_flags(void *data, struct pie_iosurface_feedback_v1 *feedback,
                 uint32_t flags)
{
   struct pie_surface *surface = data;
   surface->feedback_state.tranche_scanout =
      flags & PIE_IOSURFACE_FEEDBACK_V1_TRANCHE_FLAGS_SCANOUT;
}

static void
feedback_tranche_done(void *data, struct pie_iosurface_feedback_v1 *feedback)
{
   struct pie_surface *surface = data;
   pie_wsi_feedback_end_tranche(&surface->feedback_state);
}

static void
feedback_done(void *data, struct pie_iosurface_feedback_v1 *feedback)
{
   struct pie_surface *surface = data;
   bool offered = pie_wsi_feedback_scanout(&surface->feedback_state);
   pie_wsi_feedback_done(&surface->feedback_state);
   if (!offered && !surface->scanout_retry.pool_seen &&
       pie_wsi_feedback_scanout(&surface->feedback_state))
      pie_wsi_scanout_retry_reset(&surface->scanout_retry);
}

static const struct pie_iosurface_feedback_v1_listener feedback_listener = {
   .tranche_modifier = feedback_modifier,
   .tranche_flags = feedback_flags,
   .tranche_done = feedback_tranche_done,
   .done = feedback_done,
};

static void
surface_release_sync(struct pie_surface *surface)
{
   if (surface->sync && wl_list_empty(&surface->chains)) {
      pie_iosurface_surface_v1_destroy(surface->sync);
      surface->sync = NULL;
   }
}

static void
surface_finish(struct pie_surface *surface)
{
   surface_release_sync(surface);
   if (surface->feedback)
      pie_iosurface_feedback_v1_destroy(surface->feedback);
   if (surface->manager)
      pie_iosurface_manager_v1_destroy(surface->manager);
   if (surface->registry)
      wl_registry_destroy(surface->registry);
   if (surface->surface_wrapper)
      wl_proxy_wrapper_destroy(surface->surface_wrapper);
   if (surface->display_wrapper)
      wl_proxy_wrapper_destroy(surface->display_wrapper);
   if (surface->queue)
      wl_event_queue_destroy(surface->queue);
   if (MACH_PORT_VALID(surface->service))
      mach_port_deallocate(mach_task_self(), surface->service);
   free(surface->service_name);
}

static VkResult
surface_prepare(struct pie_surface *surface)
{
   if (surface->lost)
      return VK_ERROR_SURFACE_LOST_KHR;
   if (surface->queue)
      return VK_SUCCESS;

   surface->queue = wl_display_create_queue(surface->base.display);
   if (!surface->queue)
      goto fail;
   surface->display_wrapper = wl_proxy_create_wrapper(surface->base.display);
   if (!surface->display_wrapper)
      goto fail;
   wl_proxy_set_queue((struct wl_proxy *)surface->display_wrapper, surface->queue);
   surface->registry = wl_display_get_registry(surface->display_wrapper);
   if (!surface->registry)
      goto fail;
   wl_registry_add_listener(surface->registry, &registry_listener, surface);
   if (wl_display_roundtrip_queue(surface->base.display, surface->queue) < 0 ||
       wl_display_roundtrip_queue(surface->base.display, surface->queue) < 0 ||
       !surface->manager || !surface->done || !surface->formats ||
       !surface->service_name || surface->lost)
      goto fail;

   if (bootstrap_look_up(bootstrap_port, surface->service_name,
                          &surface->service) != KERN_SUCCESS)
      goto fail;

   if (!surface->base.surface)
      return VK_SUCCESS;

   surface->surface_wrapper = wl_proxy_create_wrapper(surface->base.surface);
   if (!surface->surface_wrapper)
      goto fail;
   wl_proxy_set_queue((struct wl_proxy *)surface->surface_wrapper, surface->queue);
   surface->feedback = pie_iosurface_manager_v1_get_surface_feedback(
      surface->manager, surface->surface_wrapper);
   if (!surface->feedback)
      goto fail;
   pie_iosurface_feedback_v1_add_listener(surface->feedback,
                                          &feedback_listener, surface);
   if (wl_display_roundtrip_queue(surface->base.display, surface->queue) < 0 ||
       surface->lost)
      goto fail;
   return VK_SUCCESS;

fail:
   surface->lost = true;
   return VK_ERROR_SURFACE_LOST_KHR;
}

static VkResult
surface_dispatch(struct pie_surface *surface, uint64_t timeout_ns)
{
   struct timespec timeout = {
      .tv_sec = timeout_ns / 1000000000,
      .tv_nsec = timeout_ns % 1000000000,
   };
   int ret = wl_display_dispatch_queue_timeout(surface->base.display,
                                                surface->queue, &timeout);
   if ((ret < 0 && errno != EAGAIN && errno != EINTR) || surface->lost) {
      surface->lost = true;
      return VK_ERROR_SURFACE_LOST_KHR;
   }
   return VK_SUCCESS;
}

static int
register_port(struct pie_surface *surface, uint32_t kind, mach_port_t port,
                uint64_t *token)
{
   struct registration {
      mach_msg_header_t header;
      mach_msg_body_t body;
      mach_msg_port_descriptor_t port;
      uint32_t kind, pad;
      uint64_t token;
   };
   struct reply {
      mach_msg_header_t header;
      int32_t status;
   };
   union {
      struct registration send;
      struct { struct reply reply; mach_msg_trailer_t trailer; } receive;
   } msg = {0};
   mach_port_t reply_port;
   if (!MACH_PORT_VALID(port) ||
       mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE,
                             &reply_port) != KERN_SUCCESS)
      return EIO;
   arc4random_buf(token, sizeof(*token));
   msg.send.header = (mach_msg_header_t) {
      .msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND,
                                 MACH_MSG_TYPE_MAKE_SEND_ONCE) | MACH_MSGH_BITS_COMPLEX,
      .msgh_size = sizeof(msg.send),
      .msgh_remote_port = surface->service,
      .msgh_local_port = reply_port,
      .msgh_id = PIE_REGISTER_ID,
   };
   msg.send.body.msgh_descriptor_count = 1;
   msg.send.port.name = port;
   msg.send.port.disposition = MACH_MSG_TYPE_COPY_SEND;
   msg.send.port.type = MACH_MSG_PORT_DESCRIPTOR;
   msg.send.kind = kind;
   msg.send.token = *token;
   kern_return_t kr = mach_msg(&msg.send.header,
      MACH_SEND_MSG | MACH_RCV_MSG | MACH_SEND_TIMEOUT | MACH_RCV_TIMEOUT,
      sizeof(msg.send), sizeof(msg.receive), reply_port, 2000, MACH_PORT_NULL);
   mach_port_destroy(mach_task_self(), reply_port);
   if (kr != KERN_SUCCESS) {
      mach_msg_return_t base = kr & ~MACH_MSG_MASK;
      if (base >= MACH_SEND_IN_PROGRESS && base < MACH_RCV_IN_PROGRESS) {
         if (MACH_MSGH_BITS_LOCAL(msg.send.header.msgh_bits) == MACH_MSG_TYPE_PORT_SEND_ONCE &&
             MACH_PORT_VALID(msg.send.header.msgh_local_port))
            mach_port_deallocate(mach_task_self(), msg.send.header.msgh_local_port);
         mach_msg_destroy(&msg.send.header);
      }
      return kr == MACH_SEND_INVALID_DEST ? EPIPE : EIO;
   }
   if (msg.receive.reply.header.msgh_id == MACH_NOTIFY_SEND_ONCE) {
      mach_msg_destroy(&msg.receive.reply.header);
      return EPIPE;
   }
   if (PIE_PROTOCOL_CHECK(msg.receive.reply.header.msgh_bits&MACH_MSGH_BITS_COMPLEX,==,0)||
       PIE_PROTOCOL_CHECK(msg.receive.reply.header.msgh_id,==,PIE_REGISTER_ID+100)||
       PIE_PROTOCOL_CHECK(msg.receive.reply.header.msgh_size,==,sizeof(struct reply))) {
      mach_msg_destroy(&msg.receive.reply.header);
      return EPROTO;
   }
   if(msg.receive.reply.status==EPROTO)return PIE_PROTOCOL_CHECK(msg.receive.reply.status,==,0);
   return msg.receive.reply.status;
}

static void *
import_port(struct pie_surface *surface, uint32_t kind, mach_port_t port)
{
   if (!MACH_PORT_VALID(port))
      return NULL;
   uint64_t token;
   int error = register_port(surface, kind, port, &token);
   mach_port_deallocate(mach_task_self(), port);
   if (error) {
      if (error != EPIPE)
         mesa_loge("PIE WSI: Mach registration failed: %s", strerror(error));
      return NULL;
   }
   if (kind == PIE_REGISTER_SURFACE)
      return pie_iosurface_manager_v1_create_buffer(surface->manager,
                                                       token >> 32, token);
   return pie_iosurface_manager_v1_import_timeline(surface->manager,
                                                      token >> 32, token);
}

static VkResult
image_memory(const struct wsi_swapchain *base, const struct wsi_image_info *info,
               struct wsi_image *wsi_image)
{
   struct pie_chain *chain = (void *)base;
   struct pie_image *image = (void *)wsi_image;
   const struct wsi_device *wsi = base->wsi;
   VkMemoryRequirements req;
   wsi->GetImageMemoryRequirements(base->device, image->base.image, &req);
   if (chain->pair.modifier != DRM_FORMAT_MOD_LINEAR) {
      const VkImageSubresource subresource = {
         .aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
      };
      wsi->GetImageSubresourceLayout(base->device, image->base.image, &subresource,
                                     &chain->plane);
      if (chain->plane.offset || !chain->plane.rowPitch || chain->plane.rowPitch > INT32_MAX)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
   uint64_t bytes = MAX2(req.size, chain->plane.rowPitch * info->create.extent.height);
   if (bytes > INT64_MAX - (PIE_WSI_IMAGE_ALIGNMENT - 1))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   bytes = ALIGN_POT(bytes, PIE_WSI_IMAGE_ALIGNMENT);
   if (chain->pair.scanout && !chain->scanout_bytes) {
      chain->scanout_bytes = bytes;
      chain->scanout_modifier = chain->pair.modifier;
      if (!scanout_fits(chain, &chain->pair, os_time_get_nano()))
         return VK_NOT_READY;
   }
   const IOSurfacePIEFormat *format = IOSurfacePIEFormatForDRMFormat(chain->pair.format);
   if (!format)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const void *keys[] = { kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerRow,
      kIOSurfaceBytesPerElement, kIOSurfacePixelFormat, kIOSurfaceAllocSize,
      kIOSurfacePIEDRMModifier, kIOSurfaceCacheMode };
   int64_t numbers[] = { info->create.extent.width, info->create.extent.height,
      chain->plane.rowPitch, 4, format->pixelFormat, bytes,
      chain->pair.modifier, kIOSurfaceCopybackCache };
   CFMutableDictionaryRef props = CFDictionaryCreateMutable(NULL, 0,
      &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
   if (!props)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   for (unsigned i = 0; i < ARRAY_SIZE(keys); i++) {
      if ((keys[i] == kIOSurfacePIEDRMModifier && numbers[i] == DRM_FORMAT_MOD_LINEAR) ||
          (keys[i] == kIOSurfaceCacheMode && chain->pair.scanout))
         continue;
      CFNumberRef number = CFNumberCreate(NULL, kCFNumberSInt64Type, &numbers[i]);
      if (!number) {
         CFRelease(props);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      CFDictionarySetValue(props, keys[i], number);
      CFRelease(number);
   }
   if (chain->pair.scanout)
      CFDictionarySetValue(props, kIOSurfacePIEScanout, kCFBooleanTrue);
   image->surface = IOSurfaceCreate(props);
   CFRelease(props);
   if (!image->surface)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (IOSurfaceGetWidth(image->surface) != info->create.extent.width ||
       IOSurfaceGetHeight(image->surface) != info->create.extent.height ||
       IOSurfaceGetBytesPerRow(image->surface) != chain->plane.rowPitch ||
       IOSurfaceGetAllocSize(image->surface) < bytes ||
       IOSurfacePIEGetDRMFormat(image->surface) != chain->pair.format ||
       IOSurfacePIEGetDRMModifier(image->surface) != chain->pair.modifier ||
       (chain->pair.scanout && !IOSurfacePIEIsScanout(image->surface)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const VkImportMemoryIOSurfaceInfoPIE import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE,
      .pNext = &pie_wsi_import,
      .ioSurface = image->surface,
   };
   const VkMemoryDedicatedAllocateInfo dedicated = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .pNext = &import,
      .image = image->base.image,
   };
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &dedicated,
      .allocationSize = req.size,
      .memoryTypeIndex = wsi_select_device_memory_type(wsi, req.memoryTypeBits),
   };
   if (alloc.memoryTypeIndex == UINT32_MAX)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   image->base.num_planes = 1;
   image->base.row_pitches[0] = chain->plane.rowPitch;
   image->base.drm_modifier = chain->pair.modifier;
   VkResult result = wsi->AllocateMemory(base->device, &alloc, &base->alloc, &image->base.memory);
   if (result != VK_SUCCESS && pie_drm_device_error())
      return VK_ERROR_DEVICE_LOST;
   return result;
}

VkResult
pie_wsi_configure_image(const struct wsi_swapchain *base,
                         const VkSwapchainCreateInfoKHR *create,
                         struct wsi_image_info *info)
{
   struct pie_chain *chain = (void *)base;
   VkResult result = wsi_configure_image(base, create, 0, info);
   if (result != VK_SUCCESS)
      return result;
   info->create.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   info->create_mem = image_memory;
   info->image_type = WSI_IMAGE_TYPE_PIE;
   if (chain->pair.modifier != DRM_FORMAT_MOD_LINEAR) {
      chain->modifiers = (VkImageDrmFormatModifierListCreateInfoEXT) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &chain->pair.modifier,
      };
      __vk_append_struct(&info->create, &chain->modifiers);
      return VK_SUCCESS;
   }
   chain->plane = (VkSubresourceLayout) {
      .rowPitch = ALIGN_POT((uint64_t)create->imageExtent.width * 4, 64),
   };
   chain->layout = (VkImageDrmFormatModifierExplicitCreateInfoEXT) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = &chain->plane,
   };
   __vk_append_struct(&info->create, &chain->layout);
   return VK_SUCCESS;
}

static void
buffer_release(void *data, struct wl_buffer *buffer)
{
}

static const struct wl_buffer_listener buffer_listener = {
   .release = buffer_release,
};

static void
image_finish(struct pie_chain *chain, struct pie_image *image)
{
   if (image->buffer)
      wl_buffer_destroy(image->buffer);
   if (image->wl_acquire)
      pie_iosurface_timeline_v1_destroy(image->wl_acquire);
   if (image->wl_release)
      pie_iosurface_timeline_v1_destroy(image->wl_release);
   const struct wsi_swapchain *base = &chain->base;
   if (image->acquire)
      base->wsi->DestroySemaphore(base->device, image->acquire, &base->alloc);
   if (image->release)
      base->wsi->DestroySemaphore(base->device, image->release, &base->alloc);
   if (image->valid)
      wsi_destroy_image(&chain->base, &image->base);
   if (image->surface)
      CFRelease(image->surface);
   memset(image, 0, sizeof(*image));
}

static VkResult
image_timeline(struct pie_chain *chain, VkSemaphore *semaphore,
               struct pie_iosurface_timeline_v1 **proxy)
{
   const struct wsi_swapchain *base = &chain->base;
   IOSurfaceTimelineRef timeline = IOSurfaceTimelineCreate(0);
   if (!timeline)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   const VkImportSemaphoreIOSurfaceTimelineInfoPIE import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_IOSURFACE_TIMELINE_INFO_PIE,
      .pNext = &pie_wsi_import,
      .timeline = timeline,
   };
   const VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .pNext = &import,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   const VkSemaphoreCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &type,
   };
   VkResult result = base->wsi->CreateSemaphore(base->device, &info, &base->alloc, semaphore);
   if (result == VK_SUCCESS) {
      *proxy = import_port(chain->surface, PIE_REGISTER_TIMELINE,
                           IOSurfaceTimelineCreateMachPort(timeline));
      if (!*proxy)
         result = VK_ERROR_SURFACE_LOST_KHR;
   }
   CFRelease(timeline);
   return result;
}

static struct vk_sync *
image_sync(VkSemaphore semaphore)
{
   return vk_semaphore_get_active_sync(vk_semaphore_from_handle(semaphore));
}

static VkResult
image_init(struct pie_chain *chain, struct pie_image *image)
{
   VkResult result = wsi_create_image(&chain->base, &chain->base.image_info, &image->base);
   if (result != VK_SUCCESS)
      return result;
   image->valid = true;
   image->buffer = import_port(chain->surface, PIE_REGISTER_SURFACE,
                                IOSurfaceCreateMachPort(image->surface));
   if (!image->buffer)
      return VK_ERROR_SURFACE_LOST_KHR;
   result = image_timeline(chain, &image->acquire, &image->wl_acquire);
   if (result != VK_SUCCESS)
      return result;
   result = image_timeline(chain, &image->release, &image->wl_release);
   if (result != VK_SUCCESS)
      return result;
   wl_buffer_add_listener(image->buffer, &buffer_listener, image);
   return VK_SUCCESS;
}

static void
frame_done(void *data, struct wl_callback *callback, uint32_t time)
{
   struct pie_chain *chain = data;
   wl_callback_destroy(callback);
   chain->frame = NULL;
   chain->hidden = false;
}

static const struct wl_callback_listener frame_listener = {
   .done = frame_done,
};

static struct wsi_image *
chain_image(struct wsi_swapchain *base, uint32_t index)
{
   struct pie_chain *chain = (void *)base;
   return &chain->images[index].base;
}

static VkResult
chain_status(struct pie_chain *chain)
{
   if (chain->retired)
      return VK_ERROR_OUT_OF_DATE_KHR;
   if (chain->status == VK_SUCCESS) {
      if (pie_drm_device_error() || vk_device_is_lost_no_report(chain->base.base.device))
         chain->status = VK_ERROR_DEVICE_LOST;
      else if (chain->surface->lost)
         chain->status = VK_ERROR_SURFACE_LOST_KHR;
      if (chain->status != VK_SUCCESS)
         pthread_cond_signal(&chain->work);
   }
   return chain->status;
}

static VkResult
chain_acquire(struct wsi_swapchain *base, const VkAcquireNextImageInfoKHR *info,
                 uint32_t *index)
{
   struct pie_chain *chain = (void *)base;
   struct pie_surface *surface = chain->surface;
   uint64_t now = os_time_get_nano();
   uint64_t deadline = info->timeout > UINT64_MAX - now ? UINT64_MAX : now + info->timeout;
   pthread_mutex_lock(&surface->lock);
   VkResult result;
   for (;;) {
      result = chain_status(chain);
      if (result != VK_SUCCESS)
         break;
      result = surface_dispatch(surface, 0);
      if (result != VK_SUCCESS)
         break;
      struct vk_sync_wait waits[PIE_MAX_IMAGES];
      unsigned count = 0;
      for (uint32_t n = 0; n < base->image_count; n++) {
         uint32_t i = (chain->next_image + n) % base->image_count;
         struct pie_image *image = &chain->images[i];
         if (image->held || image->queued)
            continue;
         struct vk_sync *sync = image_sync(image->release);
         result = vk_sync_wait(base->base.device, sync, image->release_point,
                               VK_SYNC_WAIT_COMPLETE, 0);
         if (result != VK_SUCCESS && result != VK_TIMEOUT)
            goto done;
         if (result == VK_SUCCESS) {
            if (base->fences[i] != VK_NULL_HANDLE) {
               result = base->wsi->GetFenceStatus(base->device, base->fences[i]);
               if (result == VK_NOT_READY)
                  continue;
               if (result != VK_SUCCESS)
                  goto done;
            }
            chain->next_image = (i + 1) % base->image_count;
            image->held = true;
            *index = i;
            result = chain_differs(chain, os_time_get_nano()) ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
            goto done;
         }
         waits[count++] = (struct vk_sync_wait) {
            .sync = sync,
            .wait_value = image->release_point,
         };
      }
      now = os_time_get_nano();
      if (now >= deadline) {
         result = info->timeout ? VK_TIMEOUT : VK_NOT_READY;
         break;
      }
      uint64_t delay = MIN2(deadline - now, 1000000);
      if (count) {
         pthread_mutex_unlock(&surface->lock);
         result = vk_sync_wait_many(base->base.device, count, waits, VK_SYNC_WAIT_ANY,
                                    os_time_get_absolute_timeout(delay));
         pthread_mutex_lock(&surface->lock);
         if (result != VK_SUCCESS && result != VK_TIMEOUT)
            break;
      } else {
         struct timespec pause = { 0, delay };
         pthread_mutex_unlock(&surface->lock);
         nanosleep(&pause, NULL);
         pthread_mutex_lock(&surface->lock);
      }
   }
done:
   if (result == VK_ERROR_DEVICE_LOST) {
      chain->status = result;
      pthread_cond_signal(&chain->work);
   }
   pthread_mutex_unlock(&surface->lock);
   return result;
}

static VkResult
chain_release_images(struct wsi_swapchain *base, uint32_t count, const uint32_t *indices)
{
   struct pie_chain *chain = (void *)base;
   pthread_mutex_lock(&chain->surface->lock);
   for (uint32_t i = 0; i < count; i++)
      chain->images[indices[i]].held = false;
   pthread_mutex_unlock(&chain->surface->lock);
   return VK_SUCCESS;
}

static VkRect2D
present_damage(const VkPresentRegionKHR *region)
{
   const VkRect2D full = { .extent = { INT32_MAX, INT32_MAX } };
   if (!region || !region->rectangleCount)
      return full;

   int32_t x = INT32_MAX, y = INT32_MAX;
   int64_t right = 0, bottom = 0;
   for (uint32_t i = 0; i < region->rectangleCount; i++) {
      const VkRectLayerKHR *rect = &region->pRectangles[i];
      if (rect->offset.x < 0 || rect->offset.y < 0)
         return full;
      x = MIN2(x, rect->offset.x);
      y = MIN2(y, rect->offset.y);
      right = MAX2(right, (int64_t)rect->offset.x + rect->extent.width);
      bottom = MAX2(bottom, (int64_t)rect->offset.y + rect->extent.height);
   }
   if (right > INT32_MAX || bottom > INT32_MAX || right <= x || bottom <= y)
      return full;
   return (VkRect2D) { .offset = { x, y }, .extent = { right - x, bottom - y } };
}

static bool
frame_dropped(struct pie_chain *chain)
{
   const struct pie_image *image = chain->shown;
   return vk_sync_wait(chain->base.base.device, image_sync(image->release), image->release_point,
                       VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS;
}

static VkResult
wait_for_frame(struct pie_chain *chain)
{
   struct pie_surface *surface = chain->surface;
   if (chain->base.present_mode != VK_PRESENT_MODE_FIFO_KHR)
      return VK_SUCCESS;
   uint64_t start = os_time_get_nano();
   while (chain->frame) {
      pthread_mutex_lock(&surface->lock);
      VkResult result = chain_status(chain);
      if (chain->count)
         start = os_time_get_nano();
      pthread_mutex_unlock(&surface->lock);
      if (result != VK_SUCCESS)
         return result;

      uint64_t elapsed = os_time_get_nano() - start;
      if (frame_dropped(chain)) {
         wl_callback_destroy(chain->frame);
         chain->frame = NULL;
         break;
      }
      if (elapsed >= PIE_HIDDEN_AFTER_NS) {
         if (!chain->hidden)
            chain->ask_after = PIE_HIDDEN_ASK_NS;
         if (!chain->frame_ready)
            chain->frame_ready = start;
         chain->hidden = true;
         break;
      }
      struct timespec delay = { 0, MIN2(10000000, PIE_HIDDEN_AFTER_NS - elapsed) };
      int ret = wl_display_dispatch_queue_timeout(surface->base.display, chain->queue, &delay);
      if (ret < 0 && errno != EAGAIN && errno != EINTR)
         return VK_ERROR_SURFACE_LOST_KHR;
   }
   return VK_SUCCESS;
}

static VkResult
wait_while_hidden(struct pie_chain *chain)
{
   struct pie_surface *surface = chain->surface;
   struct wl_display *display = surface->base.display;
   uint64_t end = 0;
   for (;;) {
      if (wl_display_dispatch_queue_pending(display, chain->queue) < 0)
         return VK_ERROR_SURFACE_LOST_KHR;
      if (!chain->frame)
         return VK_SUCCESS;

      const uint64_t now = os_time_get_nano();
      pthread_mutex_lock(&surface->lock);
      VkResult result = chain_status(chain);
      if (!chain->hidden && chain->frame_ready && now >= chain->frame_ready + PIE_HIDDEN_AFTER_NS) {
         chain->hidden = true;
         chain->ask_after = PIE_HIDDEN_ASK_NS;
      }
      pthread_mutex_unlock(&surface->lock);
      if (result != VK_SUCCESS || !chain->hidden)
         return result;
      if (!end)
         end = now + PIE_HIDDEN_WAIT_NS;
      if (now >= end)
         return VK_SUCCESS;

      struct timespec delay = { 0, MIN2(end - now, 10000000) };
      int ret = wl_display_dispatch_queue_timeout(display, chain->queue, &delay);
      if (ret < 0 && errno != EAGAIN && errno != EINTR)
         return VK_ERROR_SURFACE_LOST_KHR;
   }
}

static void
replace_lost_callback(struct pie_chain *chain)
{
   if (!chain->frame || !chain->hidden || !chain->frame_ready ||
       os_time_get_nano() < chain->frame_ready + chain->ask_after)
      return;
   wl_callback_destroy(chain->frame);
   chain->frame = NULL;
   chain->ask_after = MIN2(chain->ask_after * 2, PIE_HIDDEN_ASK_MAX_NS);
}

static VkResult
commit_image(struct pie_chain *chain, struct pie_image *image, uint64_t point,
             const VkRect2D *damage)
{
   if (!chain->frame) {
      chain->frame = wl_surface_frame(chain->surface_wrapper);
      if (!chain->frame)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      wl_callback_add_listener(chain->frame, &frame_listener, chain);
      chain->frame_ready = 0;
   }
   pie_iosurface_surface_v1_set_acquire_point(chain->sync_wrapper, image->wl_acquire,
                                             point >> 32, point);
   pie_iosurface_surface_v1_set_release_point(chain->sync_wrapper, image->wl_release,
                                             point >> 32, point);
   wl_surface_attach(chain->surface_wrapper, image->buffer, 0, 0);
   if (wl_surface_get_version(chain->surface_wrapper) >= WL_SURFACE_DAMAGE_BUFFER_SINCE_VERSION) {
      wl_surface_damage_buffer(chain->surface_wrapper, damage->offset.x, damage->offset.y,
                               damage->extent.width, damage->extent.height);
   } else {
      wl_surface_damage(chain->surface_wrapper, 0, 0, INT32_MAX, INT32_MAX);
   }
   wl_surface_commit(chain->surface_wrapper);
   image->release_point = point;
   chain->shown = image;
   if (wl_display_flush(chain->surface->base.display) < 0 && errno != EAGAIN)
      return VK_ERROR_SURFACE_LOST_KHR;
   return VK_SUCCESS;
}

static VkResult
chain_present(struct wsi_swapchain *base, uint32_t index, uint64_t present_id,
              const VkPresentRegionKHR *damage)
{
   struct pie_chain *chain = (void *)base;
   struct pie_surface *surface = chain->surface;
   if (index >= base->image_count)
      return VK_ERROR_OUT_OF_DATE_KHR;

   struct pie_image *image = &chain->images[index];
   pthread_mutex_lock(&surface->lock);
   VkResult result = chain_status(chain);
   if (result == VK_SUCCESS)
      result = surface_dispatch(surface, 0);
   if (result == VK_SUCCESS &&
       (!image->held || image->queued || image->release_point == UINT64_MAX ||
        chain->count == base->image_count || base->fences[index] == VK_NULL_HANDLE))
      result = VK_ERROR_OUT_OF_DATE_KHR;
   if (result == VK_SUCCESS) {
      chain->presenting = true;
      pthread_mutex_unlock(&surface->lock);
      result = wait_for_frame(chain);
      pthread_mutex_lock(&surface->lock);
      if (result == VK_SUCCESS)
         result = chain_status(chain);
      if (result == VK_SUCCESS) {
         replace_lost_callback(chain);
         const uint64_t point = image->release_point + 1;
         const bool asks = !chain->frame && base->present_mode == VK_PRESENT_MODE_MAILBOX_KHR;
         const VkRect2D area = present_damage(damage);
         uint32_t tail = (chain->head + chain->count) % base->image_count;
         chain->presents[tail] = (struct pie_present) {
            .fence = base->fences[index],
            .id = present_id,
            .point = point,
            .index = index,
            .callback = asks ? ++chain->callback : 0,
         };
         result = commit_image(chain, image, point, &area);
         image->queued = true;
         if (++chain->count == 1)
            pthread_cond_signal(&chain->work);
      }
      if (result == VK_SUCCESS && base->present_mode == VK_PRESENT_MODE_MAILBOX_KHR) {
         pthread_mutex_unlock(&surface->lock);
         result = wait_while_hidden(chain);
         pthread_mutex_lock(&surface->lock);
      }
      chain->presenting = false;
      if (chain->retired)
         pthread_cond_signal(&chain->idle);
      if (result != VK_SUCCESS && chain->status == VK_SUCCESS) {
         chain->status = result;
         if (result == VK_ERROR_SURFACE_LOST_KHR)
            surface->lost = true;
         pthread_cond_signal(&chain->work);
      }
   }
   image->held = false;
   if (result == VK_SUCCESS && chain_differs(chain, os_time_get_nano()))
      result = VK_SUBOPTIMAL_KHR;
   pthread_mutex_unlock(&surface->lock);
   return result;
}

static void
pop_present(struct pie_chain *chain)
{
   struct pie_present *present = &chain->presents[chain->head];
   chain->images[present->index].queued = false;
   chain->head = (chain->head + 1) % chain->base.image_count;
   chain->count--;
}

static void *
present_thread(void *data)
{
   struct pie_chain *chain = data;
   struct pie_surface *surface = chain->surface;
   struct wsi_swapchain *base = &chain->base;
   uint64_t failed = 0, deadline = 0;
   pthread_mutex_lock(&surface->lock);
   while (chain->count || chain_status(chain) == VK_SUCCESS) {
      if (!chain->count) {
         pthread_cond_wait(&chain->work, &surface->lock);
         continue;
      }

      const struct pie_present *present = &chain->presents[chain->head];
      struct vk_sync *acquire = image_sync(chain->images[present->index].acquire);
      pthread_mutex_unlock(&surface->lock);
      VkResult result = base->wsi->WaitForFences(base->device, 1, &present->fence,
                                                 VK_TRUE, 10000000);
      pthread_mutex_lock(&surface->lock);
      if (result == VK_TIMEOUT) {
         if (chain_status(chain) == VK_SUCCESS)
            continue;
         const uint64_t now = os_time_get_nano();
         if (!deadline)
            deadline = now + 1000000000;
         if (chain->status == VK_ERROR_DEVICE_LOST || pie_drm_device_error() ||
             vk_device_is_lost_no_report(base->base.device))
            result = VK_ERROR_DEVICE_LOST;
         else if (now < deadline)
            continue;
      }
      if (result == VK_SUCCESS)
         result = vk_sync_signal(base->base.device, acquire, present->point);
      else
         pie_vk_sync_fail(acquire, present->point);
      if (result == VK_SUCCESS && present->callback && present->callback == chain->callback)
         chain->frame_ready = os_time_get_nano();
      if (result != VK_SUCCESS && !failed)
         failed = present->id;
      if (result != VK_SUCCESS && result != VK_TIMEOUT && chain->status == VK_SUCCESS)
         chain->status = VK_ERROR_DEVICE_LOST;
      pop_present(chain);
   }
   VkResult status = chain->status;
   pthread_mutex_unlock(&surface->lock);
   if (status == VK_ERROR_DEVICE_LOST)
      vk_device_set_lost(base->base.device, "PIE presentation failed for ID %llu",
                         (unsigned long long)failed);
   return NULL;
}

static void
finish_present_queue(struct pie_chain *chain)
{
   if (chain->frame)
      wl_callback_destroy(chain->frame);
   if (chain->sync_wrapper)
      wl_proxy_wrapper_destroy(chain->sync_wrapper);
   if (chain->surface_wrapper)
      wl_proxy_wrapper_destroy(chain->surface_wrapper);
   if (chain->queue)
      wl_event_queue_destroy(chain->queue);
   pthread_cond_destroy(&chain->idle);
   pthread_cond_destroy(&chain->work);
}

static VkResult
start_present_thread(struct pie_chain *chain)
{
   struct pie_surface *surface = chain->surface;
   if (pthread_cond_init(&chain->work, NULL))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (pthread_cond_init(&chain->idle, NULL)) {
      pthread_cond_destroy(&chain->work);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   chain->queue = wl_display_create_queue(surface->base.display);
   if (!chain->queue)
      goto fail;
   chain->surface_wrapper = wl_proxy_create_wrapper(surface->base.surface);
   chain->sync_wrapper = wl_proxy_create_wrapper(surface->sync);
   if (!chain->surface_wrapper || !chain->sync_wrapper)
      goto fail;
   wl_proxy_set_queue((struct wl_proxy *)chain->surface_wrapper, chain->queue);
   wl_proxy_set_queue((struct wl_proxy *)chain->sync_wrapper, chain->queue);
   if (pthread_create(&chain->thread, NULL, present_thread, chain))
      goto fail;
   return VK_SUCCESS;

fail:
   finish_present_queue(chain);
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void
take_callback(struct pie_chain *chain, struct pie_chain *old)
{
   if (!old->frame || !old->frame_ready ||
       chain->base.present_mode != VK_PRESENT_MODE_MAILBOX_KHR)
      return;
   chain->frame = old->frame;
   chain->frame_ready = old->frame_ready;
   chain->ask_after = old->ask_after;
   chain->hidden = old->hidden;
   old->frame = NULL;
   wl_callback_set_user_data(chain->frame, chain);
   wl_proxy_set_queue((struct wl_proxy *)chain->frame, chain->queue);
   wl_display_dispatch_queue_pending(chain->surface->base.display, old->queue);
}

static bool
stop_chain(struct pie_chain *chain)
{
   if (chain->retired)
      return false;
   chain->retired = true;
   pthread_cond_signal(&chain->work);
   while (chain->presenting)
      pthread_cond_wait(&chain->idle, &chain->surface->lock);
   pthread_mutex_unlock(&chain->surface->lock);
   pthread_join(chain->thread, NULL);
   pthread_mutex_lock(&chain->surface->lock);
   return true;
}

static void
retire_chain(struct pie_chain *chain)
{
   if (stop_chain(chain))
      finish_present_queue(chain);
}

static VkResult
chain_destroy(struct wsi_swapchain *base, const VkAllocationCallbacks *alloc)
{
   struct pie_chain *chain = (void *)base;
   pthread_mutex_lock(&chain->surface->lock);
   retire_chain(chain);
   wl_list_remove(&chain->link);
   surface_release_sync(chain->surface);
   for (uint32_t i = 0; i < base->image_count; i++)
      image_finish(chain, &chain->images[i]);
   vk_free(&base->alloc, chain->images);
   wsi_swapchain_finish(base);
   pthread_mutex_unlock(&chain->surface->lock);
   vk_free(alloc, chain);
   return VK_SUCCESS;
}

static VkResult
surface_support(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                   uint32_t queue, VkBool32 *supported)
{
   struct pie_surface *surface = to_surface(base);
   pthread_mutex_lock(&surface->lock);
   VkResult result = surface_prepare(surface);
   *supported = result == VK_SUCCESS && queue < wsi->queue_family_count &&
                (wsi->queue_supports_blit & BITFIELD64_BIT(queue));
   pthread_mutex_unlock(&surface->lock);
   return result;
}

static VkResult
surface_capabilities(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                        const void *info_next, VkSurfaceCapabilities2KHR *caps)
{
   struct pie_surface *surface = to_surface(base);
   pthread_mutex_lock(&surface->lock);
   VkResult result = surface_prepare(surface);
   uint32_t formats = surface->formats;
   pthread_mutex_unlock(&surface->lock);
   if (result != VK_SUCCESS)
      return result;
   caps->surfaceCapabilities = (VkSurfaceCapabilitiesKHR) {
      .minImageCount = 3, .maxImageCount = PIE_MAX_IMAGES,
      .currentExtent = { UINT32_MAX, UINT32_MAX },
      .minImageExtent = { 1, 1 },
      .maxImageExtent = { wsi->maxImageDimension2D, wsi->maxImageDimension2D },
      .maxImageArrayLayers = 1,
      .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .supportedCompositeAlpha =
         ((formats & PIE_FORMAT_XRGB) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : 0) |
         ((formats & PIE_FORMAT_ARGB) ? VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR : 0),
      .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkSurfaceProtectedCapabilitiesKHR *protected =
      vk_find_struct(caps->pNext, SURFACE_PROTECTED_CAPABILITIES_KHR);
   if (protected)
      protected->supportsProtected = VK_FALSE;
   return VK_SUCCESS;
}

static VkResult
surface_formats(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                   uint32_t *count, VkSurfaceFormatKHR *formats)
{
   struct pie_surface *surface = to_surface(base);
   pthread_mutex_lock(&surface->lock);
   VkResult result = surface_prepare(surface);
   pthread_mutex_unlock(&surface->lock);
   if (result != VK_SUCCESS)
      return result;
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, formats, count);
   const VkFormat choices[] = { VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB };
   for (unsigned i = 0; i < ARRAY_SIZE(choices); i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, format) {
         *format = (VkSurfaceFormatKHR) { choices[i], VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
surface_formats2(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                    const void *info_next, uint32_t *count, VkSurfaceFormat2KHR *formats)
{
   VkSurfaceFormatKHR choices[2];
   uint32_t n = ARRAY_SIZE(choices);
   VkResult result = surface_formats(base, wsi, &n, choices);
   if (result != VK_SUCCESS)
      return result;
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, formats, count);
   for (uint32_t i = 0; i < n; i++) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, format) {
         format->surfaceFormat = choices[i];
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
surface_modes(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                 uint32_t *count, VkPresentModeKHR *modes)
{
   VK_OUTARRAY_MAKE_TYPED(VkPresentModeKHR, out, modes, count);
   const VkPresentModeKHR choices[] = { VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_MAILBOX_KHR };
   for (unsigned i = 0; i < ARRAY_SIZE(choices); i++) {
      vk_outarray_append_typed(VkPresentModeKHR, &out, mode) {
         *mode = choices[i];
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
surface_rectangles(VkIcdSurfaceBase *base, struct wsi_device *wsi,
                      uint32_t *count, VkRect2D *rectangles)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, rectangles, count);
   vk_outarray_append_typed(VkRect2D, &out, rectangle) {
      *rectangle = (VkRect2D) { .extent = { UINT32_MAX, UINT32_MAX } };
   }
   return vk_outarray_status(&out);
}

static bool
modifier_supported(struct wsi_device *wsi, const VkSwapchainCreateInfoKHR *create,
                   uint64_t modifier)
{
   VkDrmFormatModifierPropertiesListEXT list = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
   };
   VkFormatProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &list,
   };
   VkDrmFormatModifierPropertiesEXT modifiers[32];
   wsi->GetPhysicalDeviceFormatProperties2(wsi->pdevice, create->imageFormat, &properties);
   list.drmFormatModifierCount = MIN2(list.drmFormatModifierCount, ARRAY_SIZE(modifiers));
   list.pDrmFormatModifierProperties = modifiers;
   wsi->GetPhysicalDeviceFormatProperties2(wsi->pdevice, create->imageFormat, &properties);
   bool listed = false;
   for (uint32_t i = 0; i < list.drmFormatModifierCount; i++)
      listed |= modifiers[i].drmFormatModifier == modifier &&
                modifiers[i].drmFormatModifierPlaneCount == 1;
   if (!listed)
      return false;

   const VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = modifier,
      .sharingMode = create->imageSharingMode,
      .queueFamilyIndexCount = create->queueFamilyIndexCount,
      .pQueueFamilyIndices = create->pQueueFamilyIndices,
   };
   const VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &modifier_info,
      .format = create->imageFormat,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = vk_swapchain_usage_flags(create),
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
   };
   VkImageFormatProperties2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   return wsi->GetPhysicalDeviceImageFormatProperties2(wsi->pdevice, &info,
                                                       &image) == VK_SUCCESS &&
          create->imageExtent.width <= image.imageFormatProperties.maxExtent.width &&
          create->imageExtent.height <= image.imageFormatProperties.maxExtent.height;
}

static VkResult
surface_create_chain(VkIcdSurfaceBase *base, VkDevice device, struct wsi_device *wsi,
                        const VkSwapchainCreateInfoKHR *create,
                        const VkAllocationCallbacks *alloc,
                        struct wsi_swapchain **out)
{
   struct pie_surface *surface = to_surface(base);
   if ((create->imageFormat != VK_FORMAT_B8G8R8A8_UNORM &&
        create->imageFormat != VK_FORMAT_B8G8R8A8_SRGB) ||
       create->imageColorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkPresentModeKHR present_mode = wsi_swapchain_get_present_mode(wsi, create);
   if ((present_mode != VK_PRESENT_MODE_FIFO_KHR &&
        present_mode != VK_PRESENT_MODE_MAILBOX_KHR) ||
       create->minImageCount < 3 || create->minImageCount > PIE_MAX_IMAGES ||
       create->imageArrayLayers != 1 || create->flags ||
       !create->imageExtent.width || !create->imageExtent.height)
      return VK_ERROR_INITIALIZATION_FAILED;
   struct pie_chain *old = NULL;
   pthread_mutex_lock(&surface->lock);
   if (create->oldSwapchain) {
      VK_FROM_HANDLE(wsi_swapchain, replaced, create->oldSwapchain);
      if (stop_chain((struct pie_chain *)replaced))
         old = (struct pie_chain *)replaced;
   }
   VkResult result = pie_drm_device_error() ? VK_ERROR_DEVICE_LOST : surface_prepare(surface);
   if (result != VK_SUCCESS)
      goto done;
   result = surface_dispatch(surface, 0);
   if (result != VK_SUCCESS)
      goto done;
   if (!surface->sync) {
      surface->sync = pie_iosurface_manager_v1_get_surface(surface->manager,
                                                            surface->surface_wrapper);
      if (!surface->sync) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto done;
      }
   }
   const uint32_t format = create->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ?
                          DRM_FORMAT_XRGB8888 : DRM_FORMAT_ARGB8888;
   if (!(surface->formats & format_bit(format))) {
      result = VK_ERROR_FORMAT_NOT_SUPPORTED;
      goto done;
   }
   const struct pie_wsi_pair tiled_pair = {
      .format = format,
      .modifier = DRM_FORMAT_MOD_BROADCOM_UIF,
   };
   const bool tiled = pie_wsi_pairs_contain(&surface->pairs, surface->pairs.count, &tiled_pair) &&
                      modifier_supported(wsi, create, tiled_pair.modifier);
   const bool linear = !tiled || modifier_supported(wsi, create, DRM_FORMAT_MOD_LINEAR);
   struct pie_wsi_scanout_retry *retry = &surface->scanout_retry;
   bool scanout = scanout_available(retry, os_time_get_nano());
   bool fallback = false;
   uint64_t scanout_bytes = 0, scanout_modifier = 0;
   for (;;) {
      const struct pie_wsi_pair pair = surface_choose(surface, format, scanout,
                                                       linear || fallback, tiled && !fallback);
      struct pie_chain *chain = vk_zalloc(alloc, sizeof(*chain), 8,
                                           VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!chain) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto done;
      }
      chain->surface = surface;
      chain->pair = pair;
      chain->scanout_bytes = scanout_bytes;
      chain->scanout_modifier = scanout_modifier;
      chain->linear = linear;
      chain->tiled = tiled;
      chain->linear_fallback = fallback;
      wl_list_init(&chain->link);
      const struct wsi_base_image_params params = { .image_type = WSI_IMAGE_TYPE_PIE };
      result = wsi_swapchain_init(wsi, &chain->base, device, create, &params, alloc);
      if (result != VK_SUCCESS) {
         vk_free(alloc, chain);
         goto done;
      }
      chain->base.image_count = create->minImageCount;
      if (present_mode == VK_PRESENT_MODE_MAILBOX_KHR)
         chain->base.image_count = MAX2(chain->base.image_count, PIE_MAILBOX_IMAGES);
      chain->base.present_mode = present_mode;
      chain->base.destroy = chain_destroy;
      chain->base.get_wsi_image = chain_image;
      chain->base.acquire_next_image = chain_acquire;
      chain->base.release_images = chain_release_images;
      chain->base.queue_present = chain_present;
      chain->images = vk_zalloc(alloc, sizeof(*chain->images) * chain->base.image_count, 8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!chain->images) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      } else {
         for (uint32_t i = 0; i < chain->base.image_count; i++) {
            result = image_init(chain, &chain->images[i]);
            if (result != VK_SUCCESS)
               break;
         }
      }
      if (result == VK_SUCCESS &&
          (wl_display_roundtrip_queue(surface->base.display, surface->queue) < 0 ||
           surface->lost))
         result = VK_ERROR_SURFACE_LOST_KHR;
      if (result == VK_SUCCESS)
         result = start_present_thread(chain);
      if (result == VK_SUCCESS) {
         if (old)
            take_callback(chain, old);
         if (pair.scanout)
            pie_wsi_scanout_retry_reset(retry);
         wl_list_insert(&surface->chains, &chain->link);
         *out = &chain->base;
         mesa_logi("PIE WSI: Wayland IOSurface %ux%u %s %s scanout=%u cached=%u images=%u %s",
            create->imageExtent.width, create->imageExtent.height,
            format == DRM_FORMAT_XRGB8888 ? "XRGB8888" : "ARGB8888",
            pair.modifier == DRM_FORMAT_MOD_LINEAR ? "linear" : "uif",
            pair.scanout, !pair.scanout, chain->base.image_count,
            present_mode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "FIFO");
         goto done;
      }
      bool registered = chain->images && chain->images[0].buffer;
      if (pair.scanout) {
         scanout_bytes = chain->scanout_bytes;
         scanout_modifier = pair.modifier;
         if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            retry->pair = pair;
            retry->bytes = scanout_bytes;
            retry->count = chain->base.image_count;
         }
      }
      if (chain->images) {
         for (uint32_t i = 0; i < chain->base.image_count; i++)
            image_finish(chain, &chain->images[i]);
      }
      vk_free(alloc, chain->images);
      wsi_swapchain_finish(&chain->base);
      vk_free(alloc, chain);
      if (pair.scanout && result == VK_NOT_READY) {
         scanout = false;
         continue;
      }
      if (result != VK_ERROR_OUT_OF_DEVICE_MEMORY)
         goto done;
      if (pair.scanout) {
         scanout = false;
         uint64_t delay = pie_wsi_scanout_retry_failed(retry, os_time_get_nano());
         if (delay)
            mesa_logw("PIE WSI: scan-out allocation failed. Check again in %llu s",
                      (unsigned long long)(delay / PIE_WSI_SCANOUT_RETRY_NS));
         else
            mesa_logw("PIE WSI: scan-out allocation failed. Check for the display pool in 16 s");
      } else if (pair.modifier == DRM_FORMAT_MOD_BROADCOM_UIF) {
         fallback = true;
         mesa_logw("PIE WSI: tiled allocation failed. Using linear IOSurfaces");
      } else {
         goto done;
      }
      if (registered &&
          (wl_display_roundtrip_queue(surface->base.display, surface->queue) < 0 ||
           surface->lost)) {
         result = VK_ERROR_SURFACE_LOST_KHR;
         goto done;
      }
   }
done:
   if (old)
      finish_present_queue(old);
   surface_release_sync(surface);
   pthread_mutex_unlock(&surface->lock);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateWaylandSurfaceKHR(VkInstance instance_handle,
                              const VkWaylandSurfaceCreateInfoKHR *create,
                              const VkAllocationCallbacks *alloc, VkSurfaceKHR *out)
{
   VK_FROM_HANDLE(vk_instance, instance, instance_handle);
   struct pie_surface *surface = vk_zalloc2(&instance->alloc, alloc, sizeof(*surface),
                                              8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!surface)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   surface->base = (VkIcdSurfaceWayland) {
      .base.platform = VK_ICD_WSI_PLATFORM_WAYLAND,
      .display = create->display, .surface = create->surface,
   };
   wl_list_init(&surface->chains);
   if (pthread_mutex_init(&surface->lock, NULL)) {
      vk_free2(&instance->alloc, alloc, surface);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   *out = VkIcdSurfaceBase_to_handle(&surface->base.base);
   return VK_SUCCESS;
}

void
wsi_wl_surface_destroy(VkIcdSurfaceBase *base, VkInstance instance_handle,
                         const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(vk_instance, instance, instance_handle);
   struct pie_surface *surface = to_surface(base);
   surface_finish(surface);
   pthread_mutex_destroy(&surface->lock);
   vk_free2(&instance->alloc, alloc, surface);
}

VKAPI_ATTR VkBool32 VKAPI_CALL
wsi_GetPhysicalDeviceWaylandPresentationSupportKHR(VkPhysicalDevice physical,
                                                    uint32_t queue,
                                                    struct wl_display *display)
{
   VK_FROM_HANDLE(vk_physical_device, device, physical);
   struct wsi_device *wsi = device->wsi_device;
   if (queue >= wsi->queue_family_count ||
       !(wsi->queue_supports_blit & BITFIELD64_BIT(queue)))
      return VK_FALSE;
   struct pie_surface surface = { .base.display = display };
   wl_list_init(&surface.chains);
   VkResult result = surface_prepare(&surface);
   surface_finish(&surface);
   return result == VK_SUCCESS;
}

VkResult
wsi_wl_init_wsi(struct wsi_device *wsi, const VkAllocationCallbacks *alloc,
                  VkPhysicalDevice physical)
{
   struct wsi_interface *interface = vk_zalloc(alloc, sizeof(*interface), 8,
                                                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!interface)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   *interface = (struct wsi_interface) {
      .get_support = surface_support,
      .get_capabilities2 = surface_capabilities,
      .get_formats = surface_formats,
      .get_formats2 = surface_formats2,
      .get_present_modes = surface_modes,
      .get_present_rectangles = surface_rectangles,
      .create_swapchain = surface_create_chain,
   };
   wsi->wsi[VK_ICD_WSI_PLATFORM_WAYLAND] = interface;
   return VK_SUCCESS;
}

void
wsi_wl_finish_wsi(struct wsi_device *wsi, const VkAllocationCallbacks *alloc)
{
   vk_free(alloc, wsi->wsi[VK_ICD_WSI_PLATFORM_WAYLAND]);
   wsi->wsi[VK_ICD_WSI_PLATFORM_WAYLAND] = NULL;
}
