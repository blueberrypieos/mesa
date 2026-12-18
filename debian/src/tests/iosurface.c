/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
/* Usage: iosurface-test [Vulkan loader path] */

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_pie.h>
#include <IOSurface/IOSurfacePIE.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define VK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { fprintf(stderr, "%s returned %d\n", #x, r); exit(1); } } while (0)
#define INSTANCE(fn) PFN_vk##fn fn = (PFN_vk##fn)get(instance, "vk" #fn); CHECK(fn)
#define DEVICE(fn) PFN_vk##fn fn = (PFN_vk##fn)GetDeviceProcAddr(device, "vk" #fn); CHECK(fn)

enum { WIDTH = 64, HEIGHT = 32, PITCH = WIDTH * 4 };
static const uint64_t timeout = 10000000000ull;

static IOSurfaceRef
make_surface(uint64_t size)
{
   const IOSurfacePIEFormat *format = IOSurfacePIEFormatForDRMFormat(0x34325241);
   CHECK(format);
   const void *keys[] = { kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerRow,
      kIOSurfaceBytesPerElement, kIOSurfacePixelFormat, kIOSurfaceAllocSize };
   int64_t values[] = { WIDTH, HEIGHT, PITCH, 4, format->pixelFormat,
                        (int64_t)((size + 16383) & ~16383ull) };
   CFMutableDictionaryRef props = CFDictionaryCreateMutable(NULL, 0,
      &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
   CHECK(props);
   for (unsigned i = 0; i < COUNT(keys); i++) {
      CFNumberRef number = CFNumberCreate(NULL, kCFNumberSInt64Type, &values[i]);
      CHECK(number);
      CFDictionarySetValue(props, keys[i], number);
      CFRelease(number);
   }
   IOSurfaceRef surface = IOSurfaceCreate(props);
   CFRelease(props);
   CHECK(surface && IOSurfaceGetBytesPerRow(surface) == PITCH);
   return surface;
}

static void
check_pixels(const uint32_t *pixels)
{
   CHECK(pixels);
   for (unsigned i = 0; i < WIDTH * HEIGHT; ++i) {
      if (pixels[i] != 0xffff0000u) {
         fprintf(stderr, "Pixel %u,%u is %08x, expected ffff0000\n",
                 i % WIDTH, i / WIDTH, pixels[i]);
         exit(1);
      }
   }
}

struct import_job {
   VkDevice device;
   VkImage image;
   VkMemoryAllocateInfo allocation;
   PFN_vkAllocateMemory allocate;
   PFN_vkMapMemory map;
   PFN_vkUnmapMemory unmap;
   PFN_vkFreeMemory release;
};

static void *
stress_import(void *data)
{
   struct import_job *job = data;
   VkImportMemoryIOSurfaceInfoPIE import =
      *(const VkImportMemoryIOSurfaceInfoPIE *)job->allocation.pNext;
   VkMemoryDedicatedAllocateInfo dedicated = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = job->image };
   import.pNext = &dedicated;
   VkMemoryAllocateInfo alloc = job->allocation;
   alloc.pNext = &import;
   for (unsigned i = 0; i < 64; i++) {
      VkDeviceMemory mem;
      VK(job->allocate(job->device, &alloc, NULL, &mem));
      void *ptr;
      VK(job->map(job->device, mem, 0, VK_WHOLE_SIZE, 0, &ptr));
      CHECK(ptr);
      if (i % 2)
         job->unmap(job->device, mem);
      job->release(job->device, mem, NULL);
   }
   return NULL;
}

static bool
test_device(PFN_vkGetInstanceProcAddr get, VkInstance instance, VkPhysicalDevice gpu)
{
   INSTANCE(GetPhysicalDeviceProperties);
   INSTANCE(GetPhysicalDeviceQueueFamilyProperties);
   INSTANCE(GetPhysicalDeviceMemoryProperties);
   INSTANCE(EnumerateDeviceExtensionProperties);
   INSTANCE(CreateDevice);
   INSTANCE(GetDeviceProcAddr);
   VkPhysicalDeviceProperties props;
   GetPhysicalDeviceProperties(gpu, &props);
   uint32_t count;
   VK(EnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL));
   VkExtensionProperties exts[count + 1];
   VK(EnumerateDeviceExtensionProperties(gpu, NULL, &count, exts));
   bool supported = false;
   for (uint32_t i = 0; i < count; i++)
      if (!strcmp(exts[i].extensionName, VK_PIE_IOSURFACE_EXTENSION_NAME) &&
          exts[i].specVersion >= VK_PIE_IOSURFACE_SPEC_VERSION)
         supported = true;
   if (!supported) {
      printf("Skipping %s, VK_PIE_iosurface unavailable\n", props.deviceName);
      return false;
   }
   printf("Testing VK_PIE_iosurface on %s\n", props.deviceName);
   GetPhysicalDeviceQueueFamilyProperties(gpu, &count, NULL);
   CHECK(count);
   VkQueueFamilyProperties families[count];
   GetPhysicalDeviceQueueFamilyProperties(gpu, &count, families);
   unsigned family = 0;
   while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      family++;
   CHECK(family < count);
   float priority = 1;
   VkDeviceQueueCreateInfo queue_info = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority };
   VkPhysicalDeviceTimelineSemaphoreFeatures features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
      .timelineSemaphore = VK_TRUE };
   const char *extensions[] = { VK_PIE_IOSURFACE_EXTENSION_NAME, "VK_KHR_timeline_semaphore",
      "VK_KHR_external_memory",
      "VK_KHR_dedicated_allocation", "VK_KHR_get_memory_requirements2", "VK_KHR_bind_memory2",
      "VK_KHR_maintenance1", "VK_KHR_sampler_ycbcr_conversion", "VK_KHR_image_format_list",
      "VK_EXT_image_drm_format_modifier" };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = COUNT(extensions), .ppEnabledExtensionNames = extensions };
   VkDevice device;
   VK(CreateDevice(gpu, &dci, NULL, &device));
   DEVICE(GetDeviceQueue);
   DEVICE(CreateImage);
   DEVICE(GetImageMemoryRequirements);
   DEVICE(AllocateMemory);
   DEVICE(BindImageMemory);
   DEVICE(MapMemory);
   DEVICE(UnmapMemory);
   DEVICE(CreateSemaphore);
   DEVICE(GetSemaphoreCounterValueKHR);
   DEVICE(WaitSemaphoresKHR);
   DEVICE(SignalSemaphoreKHR);
   DEVICE(CreateCommandPool);
   DEVICE(AllocateCommandBuffers);
   DEVICE(BeginCommandBuffer);
   DEVICE(CmdPipelineBarrier);
   DEVICE(CmdClearColorImage);
   DEVICE(EndCommandBuffer);
   DEVICE(QueueSubmit);
   DEVICE(CreateFence);
   DEVICE(WaitForFences);
   DEVICE(DestroyFence);
   DEVICE(DestroyCommandPool);
   DEVICE(DestroySemaphore);
   DEVICE(DestroyImage);
   DEVICE(FreeMemory);
   DEVICE(DestroyDevice);

   VkQueue queue;
   GetDeviceQueue(device, family, 0, &queue);
   VkSubresourceLayout plane = { .rowPitch = PITCH };
   VkImageDrmFormatModifierExplicitCreateInfoEXT layout = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = 0, .drmFormatModifierPlaneCount = 1, .pPlaneLayouts = &plane };
   VkImageCreateInfo image_info = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &layout, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { WIDTH, HEIGHT, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT };
   VkImage image, alias_image;
   plane.offset = UINT64_C(1) << 32;
   CHECK(CreateImage(device, &image_info, NULL, &image) < 0);
   plane.offset = 0;
   plane.rowPitch = (UINT64_C(1) << 32) + PITCH;
   CHECK(CreateImage(device, &image_info, NULL, &image) < 0);
   plane.rowPitch = PITCH;
   VK(CreateImage(device, &image_info, NULL, &image));
   VK(CreateImage(device, &image_info, NULL, &alias_image));
   VkMemoryRequirements req;
   GetImageMemoryRequirements(device, image, &req);
   VkPhysicalDeviceMemoryProperties memory;
   GetPhysicalDeviceMemoryProperties(gpu, &memory);
   const uint32_t flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   unsigned index = 0;
   while (index < memory.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << index)) ||
           (memory.memoryTypes[index].propertyFlags & flags) != flags))
      index++;
   CHECK(index < memory.memoryTypeCount);
   IOSurfaceRef surface = make_surface(req.size);
   VkMemoryDedicatedAllocateInfo dedicated = { .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = image };
   VkImportMemoryIOSurfaceInfoPIE import = { .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE,
      .pNext = &dedicated, .ioSurface = surface };
   VkMemoryAllocateInfo allocation = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import, .allocationSize = req.size, .memoryTypeIndex = index };
   struct import_job jobs[] = {
      { device, image, allocation, AllocateMemory, MapMemory, UnmapMemory, FreeMemory },
      { device, alias_image, allocation, AllocateMemory, MapMemory, UnmapMemory, FreeMemory },
   };
   pthread_t threads[COUNT(jobs)];
   for (unsigned i = 0; i < COUNT(jobs); i++)
      CHECK(!pthread_create(&threads[i], NULL, stress_import, &jobs[i]));
   for (unsigned i = 0; i < COUNT(jobs); i++)
      CHECK(!pthread_join(threads[i], NULL));

   VkDeviceMemory mem, alias;
   VK(AllocateMemory(device, &allocation, NULL, &mem));
   dedicated.image = alias_image;
   VK(AllocateMemory(device, &allocation, NULL, &alias));
   VK(BindImageMemory(device, image, mem, 0));
   CFRelease(surface);

   IOSurfaceTimelineRef timeline = IOSurfaceTimelineCreate(1);
   CHECK(timeline);
   VkImportSemaphoreIOSurfaceTimelineInfoPIE payload = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_IOSURFACE_TIMELINE_INFO_PIE, .timeline = timeline };
   VkSemaphoreTypeCreateInfo type = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .pNext = &payload, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type };
   VkSemaphore sem, other;
   type.initialValue = 99;
   CHECK(CreateSemaphore(device, &sci, NULL, &sem) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   type.initialValue = 0;
   VK(CreateSemaphore(device, &sci, NULL, &sem));
   VK(CreateSemaphore(device, &sci, NULL, &other));
   uint64_t value;
   VK(GetSemaphoreCounterValueKHR(device, sem, &value));
   CHECK(value == 1);
   VkSemaphoreSignalInfo signal = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = sem, .value = 2 };
   VK(SignalSemaphoreKHR(device, &signal));
   CHECK(IOSurfaceTimelineGetValue(timeline) == 2);
   CHECK(IOSurfaceTimelineSignal(timeline, 5) == KERN_SUCCESS);
   VK(GetSemaphoreCounterValueKHR(device, other, &value));
   CHECK(value == 5);
   kern_return_t stale = IOSurfaceTimelineSignal(timeline, 3);
   CHECK(IOSurfaceTimelineGetValue(timeline) == 5);
   VK(GetSemaphoreCounterValueKHR(device, sem, &value));
   CHECK(value == 5);
   printf("Stale signal returned %d, counter stayed at 5\n", (int)stale);
   CFRelease(timeline);

   VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family };
   VkCommandPool pool;
   VK(CreateCommandPool(device, &pool_info, NULL, &pool));
   VkCommandBufferAllocateInfo cmd_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY };
   VkCommandBuffer cmd;
   VK(AllocateCommandBuffers(device, &cmd_info, &cmd));
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   VK(BeginCommandBuffer(cmd, &begin));
   VkImageMemoryBarrier barrier = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, NULL, 0, NULL, 1, &barrier);
   VkClearColorValue color = { .float32 = { 1, 0, 0, 1 } };
   CmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &barrier.subresourceRange);
   barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
   barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                      0, 0, NULL, 0, NULL, 1, &barrier);
   VK(EndCommandBuffer(cmd));

   uint64_t in = 6, out = 7;
   VkTimelineSemaphoreSubmitInfo points = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &in,
      .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &out };
   VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &points,
      .waitSemaphoreCount = 1, .pWaitSemaphores = &sem, .pWaitDstStageMask = &stage,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
      .signalSemaphoreCount = 1, .pSignalSemaphores = &sem };
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   VK(CreateFence(device, &fci, NULL, &fence));
   VK(QueueSubmit(queue, 1, &submit, fence));
   VkSemaphoreWaitInfo wait = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &sem, .pValues = &out };
   CHECK(WaitSemaphoresKHR(device, &wait, 10000000) == VK_TIMEOUT);
   signal.semaphore = other;
   signal.value = in;
   VK(SignalSemaphoreKHR(device, &signal));
   CHECK(IOSurfaceTimelineWait(timeline, out, 0, timeout) == KERN_SUCCESS);
   VK(WaitSemaphoresKHR(device, &wait, timeout));
   VK(WaitForFences(device, 1, &fence, VK_TRUE, timeout));
   CHECK(IOSurfaceLock(surface, kIOSurfaceLockReadOnly, NULL) == KERN_SUCCESS);
   check_pixels(IOSurfaceGetBaseAddress(surface));
   CHECK(IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, NULL) == KERN_SUCCESS);
   void *map;
   VK(MapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &map));
   void *alias_map;
   VK(MapMemory(device, alias, 0, VK_WHOLE_SIZE, 0, &alias_map));
   check_pixels(alias_map);
   UnmapMemory(device, alias);
   FreeMemory(device, alias, NULL);
   DestroyImage(device, alias_image, NULL);
   check_pixels(map);
   UnmapMemory(device, mem);
   DestroyFence(device, fence, NULL);
   DestroyCommandPool(device, pool, NULL);
   DestroySemaphore(device, other, NULL);
   VK(GetSemaphoreCounterValueKHR(device, sem, &value));
   CHECK(value == out);
   DestroySemaphore(device, sem, NULL);
   DestroyImage(device, image, NULL);
   FreeMemory(device, mem, NULL);
   DestroyDevice(device, NULL);
   puts("VK_PIE_iosurface passed, timeline 1 to 7 and 2048 red pixels");
   return true;
}

int
main(int argc, char **argv)
{
   void *loader = dlopen(argc > 1 ? argv[1] : "/usr/lib/libvulkan.1.dylib", RTLD_NOW);
   if (!loader) {
      fprintf(stderr, "%s\n", dlerror());
      return 1;
   }
   PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
   CHECK(get);
   VkInstance instance = VK_NULL_HANDLE;
   INSTANCE(CreateInstance);
   const char *instance_extensions[] = { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
      "VK_KHR_external_memory_capabilities" };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .enabledExtensionCount = COUNT(instance_extensions), .ppEnabledExtensionNames = instance_extensions };
   VK(CreateInstance(&ici, NULL, &instance));
   INSTANCE(EnumeratePhysicalDevices);
   INSTANCE(DestroyInstance);
   uint32_t count;
   VK(EnumeratePhysicalDevices(instance, &count, NULL));
   CHECK(count);
   VkPhysicalDevice devices[count];
   VK(EnumeratePhysicalDevices(instance, &count, devices));
   unsigned tested = 0;
   for (uint32_t i = 0; i < count; i++)
      tested += test_device(get, instance, devices[i]);
   CHECK(tested);
   printf("VK_PIE_iosurface passed on %u of %u enumerated devices\n", tested, count);
   DestroyInstance(instance, NULL);
   dlclose(loader);
   return 0;
}
