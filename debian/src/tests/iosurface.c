/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
/* Usage: iosurface-test [Vulkan loader path] */

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_pie.h>
#include <IOSurface/IOSurfacePIE.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern char **environ;

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define VK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { fprintf(stderr, "%s returned %d\n", #x, r); exit(1); } } while (0)
#define INSTANCE(fn) PFN_vk##fn fn = (PFN_vk##fn)get(instance, "vk" #fn); CHECK(fn)
#define DEVICE(fn) PFN_vk##fn fn = (PFN_vk##fn)GetDeviceProcAddr(device, "vk" #fn); CHECK(fn)

enum { WIDTH = 64, HEIGHT = 32, PITCH = WIDTH * 4 };
static const uint64_t timeout = 10000000000ull;

static IOSurfaceRef
make_sized_surface(uint32_t width, uint32_t height, uint64_t size)
{
   const IOSurfacePIEFormat *format = IOSurfacePIEFormatForDRMFormat(0x34325241);
   CHECK(format);
   const void *keys[] = { kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerRow,
      kIOSurfaceBytesPerElement, kIOSurfacePixelFormat, kIOSurfaceAllocSize };
   int64_t values[] = { width, height, (int64_t)width * 4, 4, format->pixelFormat,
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
   CHECK(surface && IOSurfaceGetBytesPerRow(surface) == (size_t)width * 4 &&
         IOSurfaceGetAllocSize(surface) == (size_t)values[5]);
   return surface;
}

static IOSurfaceRef
make_surface(uint64_t size)
{
   return make_sized_surface(WIDTH, HEIGHT, size);
}

static uint32_t
copy_pixel(uint32_t x, uint32_t y, uint32_t seed)
{
   return ((y << 12) | x) ^ seed;
}

static unsigned
find_memory(const VkPhysicalDeviceMemoryProperties *memory, uint32_t bits, uint32_t flags)
{
   unsigned index = 0;
   while (index < memory->memoryTypeCount &&
          (!(bits & (1u << index)) ||
           (memory->memoryTypes[index].propertyFlags & flags) != flags))
      index++;
   CHECK(index < memory->memoryTypeCount);
   return index;
}

static void
test_copy_source(PFN_vkGetDeviceProcAddr GetDeviceProcAddr, VkDevice device, VkQueue queue,
                 unsigned family, const VkPhysicalDeviceMemoryProperties *memory,
                 uint64_t extra)
{
   enum { W = 2560, H = 1440 };
   const uint64_t bytes = (uint64_t)W * H * 4;
   const uint32_t seed = extra ? 0xa5000000u : 0x5a000000u;
   DEVICE(CreateImage);
   DEVICE(GetImageMemoryRequirements);
   DEVICE(AllocateMemory);
   DEVICE(BindImageMemory);
   DEVICE(CreateBuffer);
   DEVICE(GetBufferMemoryRequirements);
   DEVICE(BindBufferMemory);
   DEVICE(MapMemory);
   DEVICE(UnmapMemory);
   DEVICE(CreateCommandPool);
   DEVICE(AllocateCommandBuffers);
   DEVICE(BeginCommandBuffer);
   DEVICE(CmdPipelineBarrier);
   DEVICE(CmdCopyImage);
   DEVICE(CmdCopyImageToBuffer);
   DEVICE(EndCommandBuffer);
   DEVICE(QueueSubmit);
   DEVICE(CreateFence);
   DEVICE(WaitForFences);
   DEVICE(DestroyFence);
   DEVICE(DestroyCommandPool);
   DEVICE(DestroyBuffer);
   DEVICE(DestroyImage);
   DEVICE(FreeMemory);

   VkSubresourceLayout plane = { .rowPitch = W * 4 };
   VkImageDrmFormatModifierExplicitCreateInfoEXT layout = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = 0, .drmFormatModifierPlaneCount = 1, .pPlaneLayouts = &plane };
   VkImageCreateInfo image_info = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &layout, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { W, H, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT, .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED };
   VkImage source;
   VK(CreateImage(device, &image_info, NULL, &source));
   VkMemoryRequirements req;
   GetImageMemoryRequirements(device, source, &req);
   CHECK(req.size <= bytes);

   IOSurfaceRef surface = make_sized_surface(W, H, bytes + extra);
   CHECK(IOSurfaceGetAllocSize(surface) == bytes + extra);
   CHECK(IOSurfaceLock(surface, 0, NULL) == KERN_SUCCESS);
   uint32_t *pixels = IOSurfaceGetBaseAddress(surface);
   CHECK(pixels);
   for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++)
         pixels[y * W + x] = copy_pixel(x, y, seed);
   CHECK(IOSurfaceUnlock(surface, 0, NULL) == KERN_SUCCESS);

   const uint32_t host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   VkMemoryDedicatedAllocateInfo dedicated = { .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = source };
   VkImportMemoryIOSurfaceInfoPIE import = { .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_IOSURFACE_INFO_PIE,
      .pNext = &dedicated, .ioSurface = surface };
   VkMemoryAllocateInfo allocation = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import, .allocationSize = bytes,
      .memoryTypeIndex = find_memory(memory, req.memoryTypeBits, host) };
   VkDeviceMemory source_memory;
   VK(AllocateMemory(device, &allocation, NULL, &source_memory));
   VK(BindImageMemory(device, source, source_memory, 0));

   image_info.pNext = NULL;
   image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
   image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   VkImage target;
   VK(CreateImage(device, &image_info, NULL, &target));
   GetImageMemoryRequirements(device, target, &req);
   allocation = (VkMemoryAllocateInfo) { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = find_memory(memory, req.memoryTypeBits, 0) };
   VkDeviceMemory target_memory;
   VK(AllocateMemory(device, &allocation, NULL, &target_memory));
   VK(BindImageMemory(device, target, target_memory, 0));

   VkBufferCreateInfo buffer_info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
   VkBuffer readback;
   VK(CreateBuffer(device, &buffer_info, NULL, &readback));
   GetBufferMemoryRequirements(device, readback, &req);
   allocation.allocationSize = req.size;
   allocation.memoryTypeIndex = find_memory(memory, req.memoryTypeBits, host);
   VkDeviceMemory readback_memory;
   VK(AllocateMemory(device, &allocation, NULL, &readback_memory));
   VK(BindBufferMemory(device, readback, readback_memory, 0));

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
   VkImageMemoryBarrier barriers[2] = {
      { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = source, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
      { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = target, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
   };
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, barriers);
   const VkImageCopy region = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .extent = { W, H, 1 } };
   CmdCopyImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
   barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, NULL, 0, NULL, 1, &barriers[1]);
   const VkBufferImageCopy back = {
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { W, H, 1 } };
   CmdCopyImageToBuffer(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &back);
   VkBufferMemoryBarrier host_read = { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = readback, .size = VK_WHOLE_SIZE };
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                      0, 0, NULL, 1, &host_read, 0, NULL);
   VK(EndCommandBuffer(cmd));
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   VK(CreateFence(device, &fci, NULL, &fence));
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd };
   VK(QueueSubmit(queue, 1, &submit, fence));
   VK(WaitForFences(device, 1, &fence, VK_TRUE, timeout));

   void *map;
   VK(MapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &map));
   const uint32_t *copied = map;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         if (copied[y * W + x] != copy_pixel(x, y, seed)) {
            fprintf(stderr, "Copied pixel %u,%u is %08x, expected %08x\n",
                    x, y, copied[y * W + x], copy_pixel(x, y, seed));
            exit(1);
         }
      }
   }
   UnmapMemory(device, readback_memory);
   DestroyFence(device, fence, NULL);
   DestroyCommandPool(device, pool, NULL);
   DestroyBuffer(device, readback, NULL);
   FreeMemory(device, readback_memory, NULL);
   DestroyImage(device, target, NULL);
   FreeMemory(device, target_memory, NULL);
   DestroyImage(device, source, NULL);
   FreeMemory(device, source_memory, NULL);
   CFRelease(surface);
   printf("Copied a %ux%u IOSurface of %llu bytes to an optimal image\n", W, H,
          (unsigned long long)(bytes + extra));
}

struct device_calls {
   PFN_vkCreateImage CreateImage;
   PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
   PFN_vkAllocateMemory AllocateMemory;
   PFN_vkBindImageMemory BindImageMemory;
   PFN_vkCreateBuffer CreateBuffer;
   PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
   PFN_vkBindBufferMemory BindBufferMemory;
   PFN_vkMapMemory MapMemory;
   PFN_vkUnmapMemory UnmapMemory;
   PFN_vkCreateCommandPool CreateCommandPool;
   PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
   PFN_vkBeginCommandBuffer BeginCommandBuffer;
   PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
   PFN_vkCmdCopyImage CmdCopyImage;
   PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer;
   PFN_vkCmdClearColorImage CmdClearColorImage;
   PFN_vkCmdFillBuffer CmdFillBuffer;
   PFN_vkEndCommandBuffer EndCommandBuffer;
   PFN_vkQueueSubmit QueueSubmit;
   PFN_vkQueueWaitIdle QueueWaitIdle;
   PFN_vkDestroyCommandPool DestroyCommandPool;
   PFN_vkDestroyBuffer DestroyBuffer;
   PFN_vkDestroyImage DestroyImage;
   PFN_vkFreeMemory FreeMemory;
};

#define LOAD(fn) calls.fn = (PFN_vk##fn)GetDeviceProcAddr(device, "vk" #fn); CHECK(calls.fn)

static struct device_calls
load_calls(PFN_vkGetDeviceProcAddr GetDeviceProcAddr, VkDevice device)
{
   struct device_calls calls;
   LOAD(CreateImage); LOAD(GetImageMemoryRequirements); LOAD(AllocateMemory);
   LOAD(BindImageMemory); LOAD(CreateBuffer); LOAD(GetBufferMemoryRequirements);
   LOAD(BindBufferMemory); LOAD(MapMemory); LOAD(UnmapMemory); LOAD(CreateCommandPool);
   LOAD(AllocateCommandBuffers); LOAD(BeginCommandBuffer); LOAD(CmdPipelineBarrier);
   LOAD(CmdCopyImage); LOAD(CmdCopyImageToBuffer); LOAD(CmdClearColorImage);
   LOAD(CmdFillBuffer); LOAD(EndCommandBuffer); LOAD(QueueSubmit); LOAD(QueueWaitIdle);
   LOAD(DestroyCommandPool); LOAD(DestroyBuffer); LOAD(DestroyImage); LOAD(FreeMemory);
   return calls;
}

static VkBuffer
host_buffer(const struct device_calls *vk, VkDevice device,
            const VkPhysicalDeviceMemoryProperties *memory, VkDeviceSize size,
            VkDeviceMemory *buffer_memory, void **map)
{
   VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
   VkBuffer buffer;
   VK(vk->CreateBuffer(device, &info, NULL, &buffer));
   VkMemoryRequirements req;
   vk->GetBufferMemoryRequirements(device, buffer, &req);
   VkMemoryAllocateInfo allocation = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = find_memory(memory, req.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
   VK(vk->AllocateMemory(device, &allocation, NULL, buffer_memory));
   VK(vk->BindBufferMemory(device, buffer, *buffer_memory, 0));
   VK(vk->MapMemory(device, *buffer_memory, 0, VK_WHOLE_SIZE, 0, map));
   return buffer;
}

static VkCommandBuffer
begin_commands(const struct device_calls *vk, VkDevice device, unsigned family, VkCommandPool *pool)
{
   VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family };
   VK(vk->CreateCommandPool(device, &pool_info, NULL, pool));
   VkCommandBufferAllocateInfo cmd_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = *pool, .commandBufferCount = 1, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY };
   VkCommandBuffer cmd;
   VK(vk->AllocateCommandBuffers(device, &cmd_info, &cmd));
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
   VK(vk->BeginCommandBuffer(cmd, &begin));
   return cmd;
}

static void
finish_commands(const struct device_calls *vk, VkQueue queue, VkCommandBuffer cmd)
{
   VK(vk->EndCommandBuffer(cmd));
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd };
   VK(vk->QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   VK(vk->QueueWaitIdle(queue));
}

static void
test_fill(PFN_vkGetDeviceProcAddr GetDeviceProcAddr, VkDevice device, VkQueue queue,
          unsigned family, const VkPhysicalDeviceMemoryProperties *memory)
{
   const struct device_calls calls = load_calls(GetDeviceProcAddr, device), *vk = &calls;
   enum { BYTES = 1 << 20 };
   VkDeviceMemory buffer_memory;
   void *map;
   VkBuffer buffer = host_buffer(vk, device, memory, BYTES, &buffer_memory, &map);
   memset(map, 0x11, BYTES);
   VkCommandPool pool;
   VkCommandBuffer cmd = begin_commands(vk, device, family, &pool);
   vk->CmdFillBuffer(cmd, buffer, 0, BYTES, 0xa5c3e1f0u);
   VkBufferMemoryBarrier barrier = { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer, .size = VK_WHOLE_SIZE };
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 1, &barrier, 0, NULL);
   vk->CmdFillBuffer(cmd, buffer, 65536, 3 * 65536, 0);
   barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 0, NULL, 1, &barrier, 0, NULL);
   finish_commands(vk, queue, cmd);
   const uint32_t *words = map;
   for (uint32_t i = 0; i < BYTES / 4; i++) {
      uint32_t expected = i >= 65536 / 4 && i < 4 * 65536 / 4 ? 0 : 0xa5c3e1f0u;
      if (words[i] != expected) {
         fprintf(stderr, "Filled word %u is %08x, expected %08x\n", i, words[i], expected);
         exit(1);
      }
   }
   vk->UnmapMemory(device, buffer_memory);
   vk->DestroyCommandPool(device, pool, NULL);
   vk->DestroyBuffer(device, buffer, NULL);
   vk->FreeMemory(device, buffer_memory, NULL);
   printf("Filled 1 MiB with a pattern and 192 KiB with zeros\n");
}

static void
test_offset_source(PFN_vkGetDeviceProcAddr GetDeviceProcAddr, VkDevice device, VkQueue queue,
                   unsigned family, const VkPhysicalDeviceMemoryProperties *memory)
{
   const struct device_calls calls = load_calls(GetDeviceProcAddr, device), *vk = &calls;
   enum { W = 128, H = 64, OFFSET = 65536 };
   const uint32_t seed = 0x3c000000u;
   VkSubresourceLayout plane = { .rowPitch = W * 4 };
   VkImageDrmFormatModifierExplicitCreateInfoEXT layout = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = 0, .drmFormatModifierPlaneCount = 1, .pPlaneLayouts = &plane };
   VkImageCreateInfo image_info = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &layout, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { W, H, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT, .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED };
   VkImage source;
   VK(vk->CreateImage(device, &image_info, NULL, &source));
   VkMemoryRequirements req;
   vk->GetImageMemoryRequirements(device, source, &req);
   CHECK(OFFSET % req.alignment == 0);
   VkMemoryAllocateInfo allocation = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = OFFSET + req.size,
      .memoryTypeIndex = find_memory(memory, req.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
   VkDeviceMemory source_memory;
   VK(vk->AllocateMemory(device, &allocation, NULL, &source_memory));
   VK(vk->BindImageMemory(device, source, source_memory, OFFSET));
   void *map;
   VK(vk->MapMemory(device, source_memory, 0, VK_WHOLE_SIZE, 0, &map));
   memset(map, 0x77, OFFSET);
   uint32_t *pixels = (uint32_t *)((char *)map + OFFSET);
   for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++)
         pixels[y * W + x] = copy_pixel(x, y, seed);
   vk->UnmapMemory(device, source_memory);

   image_info.pNext = NULL;
   image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
   image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   VkImage target;
   VK(vk->CreateImage(device, &image_info, NULL, &target));
   vk->GetImageMemoryRequirements(device, target, &req);
   allocation.allocationSize = req.size;
   allocation.memoryTypeIndex = find_memory(memory, req.memoryTypeBits, 0);
   VkDeviceMemory target_memory;
   VK(vk->AllocateMemory(device, &allocation, NULL, &target_memory));
   VK(vk->BindImageMemory(device, target, target_memory, 0));
   VkDeviceMemory readback_memory;
   void *readback_map;
   VkBuffer readback = host_buffer(vk, device, memory, W * H * 4, &readback_memory, &readback_map);

   VkCommandPool pool;
   VkCommandBuffer cmd = begin_commands(vk, device, family, &pool);
   VkImageMemoryBarrier barriers[2] = {
      { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = source, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
      { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = target, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } },
   };
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, barriers);
   VkClearColorValue zero = { .uint32 = { 0, 0, 0, 0 } };
   vk->CmdClearColorImage(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1,
                          &barriers[1].subresourceRange);
   barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   barriers[1].oldLayout = barriers[1].newLayout;
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &barriers[1]);
   const VkImageCopy region = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .srcOffset = { 3, 5, 0 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .dstOffset = { 1, 2, 0 },
      .extent = { 37, 29, 1 } };
   vk->CmdCopyImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
   barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, NULL, 0, NULL, 1, &barriers[1]);
   const VkBufferImageCopy back = {
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { W, H, 1 } };
   vk->CmdCopyImageToBuffer(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &back);
   VkBufferMemoryBarrier host_read = { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = readback, .size = VK_WHOLE_SIZE };
   vk->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                          0, 0, NULL, 1, &host_read, 0, NULL);
   finish_commands(vk, queue, cmd);
   const uint32_t *copied = readback_map;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         bool inside = x >= 1 && x < 38 && y >= 2 && y < 31;
         uint32_t expected = inside ? copy_pixel(x + 2, y + 3, seed) : 0;
         if (copied[y * W + x] != expected) {
            fprintf(stderr, "Offset copy pixel %u,%u is %08x, expected %08x\n",
                    x, y, copied[y * W + x], expected);
            exit(1);
         }
      }
   }
   vk->UnmapMemory(device, readback_memory);
   vk->DestroyCommandPool(device, pool, NULL);
   vk->DestroyBuffer(device, readback, NULL);
   vk->FreeMemory(device, readback_memory, NULL);
   vk->DestroyImage(device, target, NULL);
   vk->FreeMemory(device, target_memory, NULL);
   vk->DestroyImage(device, source, NULL);
   vk->FreeMemory(device, source_memory, NULL);
   printf("Copied part of a linear image bound at offset %u\n", OFFSET);
}

static VkResult
test_buffer_on_iosurface(PFN_vkGetDeviceProcAddr GetDeviceProcAddr, VkDevice device,
                         VkDeviceMemory imported)
{
   const struct device_calls calls = load_calls(GetDeviceProcAddr, device), *vk = &calls;
   PFN_vkDestroyBuffer DestroyBuffer = vk->DestroyBuffer;
   VkBufferCreateInfo info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 4096,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
   VkBuffer buffer;
   VK(vk->CreateBuffer(device, &info, NULL, &buffer));
   VkResult bound = vk->BindBufferMemory(device, buffer, imported, 0);
   DestroyBuffer(device, buffer, NULL);
   printf("Binding a buffer to imported IOSurface memory returned %d\n", (int)bound);
   return bound;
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

static const char *program;

struct timeline_device {
   VkDevice device;
   VkQueue queue;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr;
};

static VkSemaphore
import_timeline(struct timeline_device *td, IOSurfaceTimelineRef timeline)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(CreateSemaphore);
   VkImportSemaphoreIOSurfaceTimelineInfoPIE payload = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_IOSURFACE_TIMELINE_INFO_PIE, .timeline = timeline };
   VkSemaphoreTypeCreateInfo type = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .pNext = &payload, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type };
   VkSemaphore semaphore;
   VK(CreateSemaphore(device, &sci, NULL, &semaphore));
   return semaphore;
}

static void
submit_points(struct timeline_device *td, VkSemaphore wait, uint64_t wait_value,
              VkSemaphore signal, uint64_t signal_value, VkCommandBuffer cmd, VkFence fence)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(QueueSubmit);
   VkTimelineSemaphoreSubmitInfo points = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = wait ? 1 : 0, .pWaitSemaphoreValues = &wait_value,
      .signalSemaphoreValueCount = signal ? 1 : 0, .pSignalSemaphoreValues = &signal_value };
   VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &points,
      .waitSemaphoreCount = wait ? 1 : 0, .pWaitSemaphores = &wait, .pWaitDstStageMask = &stage,
      .commandBufferCount = cmd ? 1 : 0, .pCommandBuffers = &cmd,
      .signalSemaphoreCount = signal ? 1 : 0, .pSignalSemaphores = &signal };
   VK(QueueSubmit(td->queue, 1, &submit, fence));
}

static bool
is_pending(IOSurfaceTimelineRef timeline, uint64_t value)
{
   return IOSurfaceTimelineWait(timeline, value, kIOSurfaceTimelineWaitPending, 0) == KERN_SUCCESS;
}

static int
consume_pending(void)
{
   mach_port_t *ports = NULL;
   mach_msg_type_number_t count = 0;
   CHECK(mach_ports_lookup(mach_task_self(), &ports, &count) == KERN_SUCCESS && count && ports);
   IOSurfaceTimelineRef timeline = IOSurfaceTimelineLookupFromMachPort(ports[0]);
   CHECK(timeline);
   CHECK(is_pending(timeline, 1));
   CHECK(IOSurfaceTimelineGetValue(timeline) == 0);
   printf("Consumer saw point 1 pending before it was signalled\n");
   fflush(stdout);
   CHECK(IOSurfaceTimelineWait(timeline, 1, 0, timeout) == KERN_SUCCESS);
   CFRelease(timeline);
   return 0;
}

struct delayed_signal {
   IOSurfaceTimelineRef timeline;
   uint64_t value;
   unsigned seconds;
};

static void *
signal_later(void *data)
{
   struct delayed_signal *signal = data;
   sleep(signal->seconds);
   CHECK(IOSurfaceTimelineSignal(signal->timeline, signal->value) == KERN_SUCCESS);
   return NULL;
}

static uint64_t
now_ms(void)
{
   struct timespec time;
   CHECK(!clock_gettime(CLOCK_MONOTONIC, &time));
   return (uint64_t)time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

static void
test_pending_points(struct timeline_device *td, VkCommandBuffer cmd)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(CreateSemaphore);
   DEVICE(CreateFence);
   DEVICE(WaitForFences);
   DEVICE(DestroyFence);
   DEVICE(DestroySemaphore);

   IOSurfaceTimelineRef gate = IOSurfaceTimelineCreate(0), produced = IOSurfaceTimelineCreate(0);
   CHECK(gate && produced);
   VkSemaphore gate_sem = import_timeline(td, gate), produced_sem = import_timeline(td, produced);
   submit_points(td, gate_sem, 1, produced_sem, 1, cmd, VK_NULL_HANDLE);
   CHECK(is_pending(produced, 1));
   CHECK(IOSurfaceTimelineGetValue(produced) == 0);
   printf("Signal point pending when vkQueueSubmit returned\n");

   mach_port_t port = IOSurfaceTimelineCreateMachPort(produced);
   CHECK(MACH_PORT_VALID(port));
   CHECK(mach_ports_register(mach_task_self(), &port, 1) == KERN_SUCCESS);
   pid_t child;
   char *const args[] = { (char *)program, "--consumer", NULL };
   CHECK(!posix_spawn(&child, program, NULL, NULL, args, environ));
   CHECK(mach_ports_register(mach_task_self(), NULL, 0) == KERN_SUCCESS);
   mach_port_deallocate(mach_task_self(), port);
   usleep(500000);
   CHECK(IOSurfaceTimelineGetValue(produced) == 0);
   CHECK(IOSurfaceTimelineSignal(gate, 1) == KERN_SUCCESS);
   CHECK(IOSurfaceTimelineWait(produced, 1, 0, timeout) == KERN_SUCCESS);
   int status;
   CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
   printf("Another process waited for the pending point\n");

   IOSurfaceTimelineRef foreign = IOSurfaceTimelineCreate(0), result = IOSurfaceTimelineCreate(0);
   CHECK(foreign && result);
   CHECK(IOSurfaceTimelineAddPending(foreign, 1) == KERN_SUCCESS);
   VkSemaphore foreign_sem = import_timeline(td, foreign), result_sem = import_timeline(td, result);
   VkSemaphoreCreateInfo binary_info = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
   VkSemaphore binary;
   VK(CreateSemaphore(device, &binary_info, NULL, &binary));
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   VK(CreateFence(device, &fci, NULL, &fence));
   struct delayed_signal release = { foreign, 1, 5 };
   pthread_t thread;
   CHECK(!pthread_create(&thread, NULL, signal_later, &release));
   uint64_t start = now_ms();
   {
      DEVICE(QueueSubmit);
      uint64_t values[2] = { 1, 0 };
      VkSemaphore signals[2] = { result_sem, binary };
      uint64_t wait_value = 1;
      VkTimelineSemaphoreSubmitInfo points = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &wait_value,
         .signalSemaphoreValueCount = 2, .pSignalSemaphoreValues = values };
      VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &points,
         .waitSemaphoreCount = 1, .pWaitSemaphores = &foreign_sem, .pWaitDstStageMask = &stage,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
         .signalSemaphoreCount = 2, .pSignalSemaphores = signals };
      VK(QueueSubmit(td->queue, 1, &submit, VK_NULL_HANDLE));
      VkSubmitInfo after = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .waitSemaphoreCount = 1, .pWaitSemaphores = &binary, .pWaitDstStageMask = &stage };
      VK(QueueSubmit(td->queue, 1, &after, fence));
   }
   uint64_t elapsed = now_ms() - start;
   CHECK(elapsed < 2000);
   CHECK(IOSurfaceTimelineGetValue(foreign) == 0);
   printf("A submit waiting on a binary semaphore returned after %llu ms while the first waited on another timeline\n",
          (unsigned long long)elapsed);
   VK(WaitForFences(device, 1, &fence, VK_TRUE, timeout));
   CHECK(!pthread_join(thread, NULL));
   CHECK(IOSurfaceTimelineWait(result, 1, 0, timeout) == KERN_SUCCESS);
   DestroyFence(device, fence, NULL);
   DestroySemaphore(device, binary, NULL);
   DestroySemaphore(device, foreign_sem, NULL);
   DestroySemaphore(device, result_sem, NULL);
   DestroySemaphore(device, gate_sem, NULL);
   DestroySemaphore(device, produced_sem, NULL);
   CFRelease(gate);
   CFRelease(produced);
   CFRelease(foreign);
   CFRelease(result);
}

struct queue_job {
   struct timeline_device td;
   VkCommandBuffer cmd;
   IOSurfaceTimelineRef timeline;
   VkSemaphore semaphore;
};

enum { QUEUE_POINTS = 64 };

static void *
signal_points(void *data)
{
   struct queue_job *job = data;
   for (uint64_t value = 1; value <= QUEUE_POINTS; value++) {
      submit_points(&job->td, VK_NULL_HANDLE, 0, job->semaphore, value, job->cmd, VK_NULL_HANDLE);
      CHECK(is_pending(job->timeline, value));
   }
   return NULL;
}

static VkCommandBuffer
clear_commands(struct timeline_device *td, unsigned family, const VkPhysicalDeviceMemoryProperties *memory,
               VkImage *image, VkDeviceMemory *image_memory, VkCommandPool *pool)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(CreateImage);
   DEVICE(GetImageMemoryRequirements);
   DEVICE(AllocateMemory);
   DEVICE(BindImageMemory);
   DEVICE(CreateCommandPool);
   DEVICE(AllocateCommandBuffers);
   DEVICE(BeginCommandBuffer);
   DEVICE(CmdPipelineBarrier);
   DEVICE(CmdClearColorImage);
   DEVICE(EndCommandBuffer);
   VkImageCreateInfo image_info = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { 64, 64, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT };
   VK(CreateImage(device, &image_info, NULL, image));
   VkMemoryRequirements req;
   GetImageMemoryRequirements(device, *image, &req);
   VkMemoryAllocateInfo allocation = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = find_memory(memory, req.memoryTypeBits, 0) };
   VK(AllocateMemory(device, &allocation, NULL, image_memory));
   VK(BindImageMemory(device, *image, *image_memory, 0));
   VkCommandPoolCreateInfo pool_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family };
   VK(CreateCommandPool(device, &pool_info, NULL, pool));
   VkCommandBufferAllocateInfo cmd_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = *pool, .commandBufferCount = 1, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY };
   VkCommandBuffer cmd;
   VK(AllocateCommandBuffers(device, &cmd_info, &cmd));
   VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT };
   VK(BeginCommandBuffer(cmd, &begin));
   VkImageMemoryBarrier barrier = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = *image, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
   CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0, 0, NULL, 0, NULL, 1, &barrier);
   VkClearColorValue color = { .float32 = { 0, 1, 0, 1 } };
   CmdClearColorImage(cmd, *image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &barrier.subresourceRange);
   VK(EndCommandBuffer(cmd));
   return cmd;
}

static VkDevice
create_test_device(PFN_vkGetInstanceProcAddr get, VkInstance instance, VkPhysicalDevice gpu,
                   unsigned family, uint32_t queues)
{
   INSTANCE(CreateDevice);
   float priorities[2] = { 1, 1 };
   VkDeviceQueueCreateInfo queue_info = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = queues, .pQueuePriorities = priorities };
   VkPhysicalDeviceTimelineSemaphoreFeatures features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
      .timelineSemaphore = VK_TRUE };
   const char *extensions[] = { VK_PIE_IOSURFACE_EXTENSION_NAME, "VK_KHR_timeline_semaphore",
      "VK_KHR_external_memory", "VK_KHR_dedicated_allocation", "VK_KHR_get_memory_requirements2",
      "VK_KHR_bind_memory2", "VK_KHR_maintenance1", "VK_KHR_sampler_ycbcr_conversion",
      "VK_KHR_image_format_list", "VK_EXT_image_drm_format_modifier" };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = COUNT(extensions), .ppEnabledExtensionNames = extensions };
   VkDevice device;
   VK(CreateDevice(gpu, &dci, NULL, &device));
   return device;
}

static unsigned
graphics_family(PFN_vkGetInstanceProcAddr get, VkInstance instance, VkPhysicalDevice gpu,
                uint32_t *queues)
{
   INSTANCE(GetPhysicalDeviceQueueFamilyProperties);
   uint32_t count;
   GetPhysicalDeviceQueueFamilyProperties(gpu, &count, NULL);
   CHECK(count);
   VkQueueFamilyProperties families[count];
   GetPhysicalDeviceQueueFamilyProperties(gpu, &count, families);
   unsigned family = 0;
   while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      family++;
   CHECK(family < count);
   *queues = families[family].queueCount;
   return family;
}

static void
test_fence_then_read(struct timeline_device *td, VkCommandBuffer cmd)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(CreateFence);
   DEVICE(WaitForFences);
   DEVICE(ResetFences);
   DEVICE(DestroyFence);
   DEVICE(DestroySemaphore);
   IOSurfaceTimelineRef timeline = IOSurfaceTimelineCreate(0);
   CHECK(timeline);
   VkSemaphore semaphore = import_timeline(td, timeline);
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   VK(CreateFence(device, &fci, NULL, &fence));
   for (uint64_t value = 1; value <= 64; value++) {
      submit_points(td, VK_NULL_HANDLE, 0, semaphore, value, cmd, fence);
      VK(WaitForFences(device, 1, &fence, VK_TRUE, timeout));
      CHECK(IOSurfaceTimelineGetValue(timeline) == value);
      VK(ResetFences(device, 1, &fence));
   }
   DestroyFence(device, fence, NULL);
   DestroySemaphore(device, semaphore, NULL);
   CFRelease(timeline);
   printf("The imported timeline held each value when its fence wait returned\n");
}

static void
test_chain(struct timeline_device *td, VkCommandBuffer cmd)
{
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(DestroySemaphore);
   enum { LINKS = 200 };
   IOSurfaceTimelineRef timeline = IOSurfaceTimelineCreate(0);
   CHECK(timeline);
   VkSemaphore semaphore = import_timeline(td, timeline);
   uint64_t start = now_ms();
   for (uint64_t value = 1; value <= LINKS; value++)
      submit_points(td, value > 1 ? semaphore : VK_NULL_HANDLE, value - 1, semaphore, value,
                    cmd, VK_NULL_HANDLE);
   CHECK(IOSurfaceTimelineWait(timeline, LINKS, 0, timeout) == KERN_SUCCESS);
   uint64_t elapsed = now_ms() - start;
   printf("%u submits that each wait for the previous point took %llu ms\n", LINKS,
          (unsigned long long)elapsed);
   CHECK(elapsed < 1000);
   DestroySemaphore(device, semaphore, NULL);
   CFRelease(timeline);
}

struct child_device {
   PFN_vkGetInstanceProcAddr get;
   VkInstance instance;
   VkPhysicalDevice gpu;
   unsigned family;
   struct timeline_device td;
};

static struct child_device
open_child_device(void)
{
   struct child_device child;
   void *loader = dlopen("/usr/lib/libvulkan.1.dylib", RTLD_NOW);
   CHECK(loader);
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
   INSTANCE(GetDeviceProcAddr);
   uint32_t devices = 1;
   VkPhysicalDevice gpu;
   VkResult listed = EnumeratePhysicalDevices(instance, &devices, &gpu);
   CHECK((listed == VK_SUCCESS || listed == VK_INCOMPLETE) && devices == 1);
   uint32_t queues;
   unsigned family = graphics_family(get, instance, gpu, &queues);
   struct timeline_device td = { .GetDeviceProcAddr = GetDeviceProcAddr };
   td.device = create_test_device(get, instance, gpu, family, 1);
   VkDevice device = td.device;
   DEVICE(GetDeviceQueue);
   GetDeviceQueue(device, family, 0, &td.queue);
   child = (struct child_device) { get, instance, gpu, family, td };
   return child;
}

static int
produce_and_exit(void)
{
   mach_port_t *ports = NULL;
   mach_msg_type_number_t count = 0;
   CHECK(mach_ports_lookup(mach_task_self(), &ports, &count) == KERN_SUCCESS && count >= 2);
   IOSurfaceTimelineRef gate = IOSurfaceTimelineLookupFromMachPort(ports[0]);
   IOSurfaceTimelineRef produced = IOSurfaceTimelineLookupFromMachPort(ports[1]);
   CHECK(gate && produced);
   struct child_device child = open_child_device();
   struct timeline_device td = child.td;
   VkSemaphore gate_sem = import_timeline(&td, gate), produced_sem = import_timeline(&td, produced);
   submit_points(&td, gate_sem, 1, produced_sem, 1, VK_NULL_HANDLE, VK_NULL_HANDLE);
   CHECK(is_pending(produced, 1));
   fflush(stdout);
   _exit(0);
}

static int
publish_and_exit(void)
{
   mach_port_t *ports = NULL;
   mach_msg_type_number_t count = 0;
   CHECK(mach_ports_lookup(mach_task_self(), &ports, &count) == KERN_SUCCESS && count >= 1);
   IOSurfaceTimelineRef published = IOSurfaceTimelineLookupFromMachPort(ports[0]);
   CHECK(published);
   struct child_device child = open_child_device();
   PFN_vkGetInstanceProcAddr get = child.get;
   VkInstance instance = child.instance;
   INSTANCE(GetPhysicalDeviceMemoryProperties);
   INSTANCE(DestroyInstance);
   VkPhysicalDeviceMemoryProperties memory;
   GetPhysicalDeviceMemoryProperties(child.gpu, &memory);
   struct timeline_device *td = &child.td;
   VkDevice device = td->device;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr = td->GetDeviceProcAddr;
   DEVICE(CreateSemaphore);
   DEVICE(WaitSemaphoresKHR);
   DEVICE(QueueSubmit);
   DEVICE(DestroySemaphore);
   DEVICE(DestroyCommandPool);
   DEVICE(DestroyImage);
   DEVICE(FreeMemory);
   DEVICE(DestroyDevice);
   VkImage image;
   VkDeviceMemory image_memory;
   VkCommandPool pool;
   VkCommandBuffer cmd = clear_commands(td, child.family, &memory, &image, &image_memory, &pool);
   VkSemaphore imported = import_timeline(td, published);
   VkSemaphoreTypeCreateInfo type = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type };
   VkSemaphore driver;
   VK(CreateSemaphore(device, &sci, NULL, &driver));
   VkSemaphore signals[2] = { imported, driver };
   uint64_t values[2] = { 1, 1 };
   VkTimelineSemaphoreSubmitInfo points = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 2, .pSignalSemaphoreValues = values };
   VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &points,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
      .signalSemaphoreCount = 2, .pSignalSemaphores = signals };
   VK(QueueSubmit(td->queue, 1, &submit, VK_NULL_HANDLE));
   VkSemaphoreWaitInfo wait = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &driver, .pValues = &values[1] };
   VK(WaitSemaphoresKHR(device, &wait, timeout));
   DestroySemaphore(device, driver, NULL);
   DestroySemaphore(device, imported, NULL);
   DestroyCommandPool(device, pool, NULL);
   DestroyImage(device, image, NULL);
   FreeMemory(device, image_memory, NULL);
   DestroyDevice(device, NULL);
   DestroyInstance(instance, NULL);
   _exit(0);
}

static void
test_publish_at_destroy(void)
{
   for (unsigned round = 0; round < 8; round++) {
      IOSurfaceTimelineRef published = IOSurfaceTimelineCreate(0);
      CHECK(published);
      mach_port_t port = IOSurfaceTimelineCreateMachPort(published);
      CHECK(MACH_PORT_VALID(port));
      CHECK(mach_ports_register(mach_task_self(), &port, 1) == KERN_SUCCESS);
      pid_t child;
      char *const args[] = { (char *)program, "--publisher", NULL };
      CHECK(!posix_spawn(&child, program, NULL, NULL, args, environ));
      CHECK(mach_ports_register(mach_task_self(), NULL, 0) == KERN_SUCCESS);
      mach_port_deallocate(mach_task_self(), port);
      int status;
      CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
      CHECK(IOSurfaceTimelineGetValue(published) == 1);
      CFRelease(published);
   }
   printf("Producers that waited on a driver semaphore and destroyed the device published their points\n");
}

static bool
failed_notification(const mach_msg_header_t *message, size_t size, IOSurfaceTimelineID expected)
{
   IOSurfaceTimelineID id;
   uint64_t value, cookie;
   kern_return_t result;
   return IOSurfaceTimelinePIEParseNotification(message, size, &id, &value, &cookie, &result) &&
          id == expected && value == 1 && cookie == 42 && result == kIOReturnAborted;
}

static void
test_dead_producer(void)
{
   IOSurfaceTimelineRef gate = IOSurfaceTimelineCreate(0), produced = IOSurfaceTimelineCreate(0);
   CHECK(gate && produced);
   mach_port_t wake;
   CHECK(mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &wake) == KERN_SUCCESS);
   CHECK(IOSurfaceTimelineNotify(produced, 1, wake, 42) == KERN_SUCCESS);
   mach_port_t ports[2] = { IOSurfaceTimelineCreateMachPort(gate),
                            IOSurfaceTimelineCreateMachPort(produced) };
   CHECK(MACH_PORT_VALID(ports[0]) && MACH_PORT_VALID(ports[1]));
   CHECK(mach_ports_register(mach_task_self(), ports, 2) == KERN_SUCCESS);
   pid_t child;
   char *const args[] = { (char *)program, "--producer", NULL };
   CHECK(!posix_spawn(&child, program, NULL, NULL, args, environ));
   CHECK(mach_ports_register(mach_task_self(), NULL, 0) == KERN_SUCCESS);
   mach_port_deallocate(mach_task_self(), ports[0]);
   mach_port_deallocate(mach_task_self(), ports[1]);
   int status;
   CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
   CHECK(IOSurfaceTimelineWait(produced, 1, 0, timeout) == kIOReturnAborted);
   union {
      mach_msg_header_t header;
      unsigned char bytes[kIOSurfaceTimelineNotificationSize];
   } message;
   CHECK(mach_msg(&message.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0,
                  sizeof(message), wake, 10000, MACH_PORT_NULL) == KERN_SUCCESS);
   CHECK(failed_notification(&message.header, sizeof(message), IOSurfaceTimelineGetID(produced)));
   CHECK(mach_port_mod_refs(mach_task_self(), wake, MACH_PORT_RIGHT_RECEIVE, -1) == KERN_SUCCESS);
   CHECK(IOSurfaceTimelineSignal(gate, 1) == KERN_SUCCESS);
   CHECK(IOSurfaceTimelineWait(produced, 1, 0, 0) == kIOReturnAborted);
   CFRelease(gate);
   CFRelease(produced);
   printf("The producer's pending point failed when it exited\n");
}

static void
test_timelines(PFN_vkGetInstanceProcAddr get, VkInstance instance, VkPhysicalDevice gpu,
               unsigned family, uint32_t queue_count)
{
   INSTANCE(GetDeviceProcAddr);
   INSTANCE(GetPhysicalDeviceMemoryProperties);
   VkPhysicalDeviceMemoryProperties memory;
   GetPhysicalDeviceMemoryProperties(gpu, &memory);
   const bool shared = queue_count >= 2;
   struct queue_job jobs[2];
   VkImage images[2];
   VkDeviceMemory image_memory[2];
   VkCommandPool pools[2];
   for (unsigned i = 0; i < 2; i++) {
      jobs[i].td.GetDeviceProcAddr = GetDeviceProcAddr;
      if (i == 0 || !shared)
         jobs[i].td.device = create_test_device(get, instance, gpu, family, shared ? 2 : 1);
      else
         jobs[i].td.device = jobs[0].td.device;
      VkDevice device = jobs[i].td.device;
      DEVICE(GetDeviceQueue);
      GetDeviceQueue(device, family, shared ? i : 0, &jobs[i].td.queue);
      jobs[i].cmd = clear_commands(&jobs[i].td, family, &memory, &images[i], &image_memory[i], &pools[i]);
      jobs[i].timeline = IOSurfaceTimelineCreate(0);
      CHECK(jobs[i].timeline);
      jobs[i].semaphore = import_timeline(&jobs[i].td, jobs[i].timeline);
   }

   test_pending_points(&jobs[0].td, jobs[0].cmd);

   pthread_t threads[2];
   for (unsigned i = 0; i < 2; i++)
      CHECK(!pthread_create(&threads[i], NULL, signal_points, &jobs[i]));
   for (unsigned i = 0; i < 2; i++)
      CHECK(!pthread_join(threads[i], NULL));
   for (unsigned i = 0; i < 2; i++)
      CHECK(IOSurfaceTimelineWait(jobs[i].timeline, QUEUE_POINTS, 0, timeout) == KERN_SUCCESS);
   printf("Two %s signalled %u imported timeline points each\n",
          shared ? "queues" : "devices", QUEUE_POINTS);
   test_fence_then_read(&jobs[0].td, jobs[0].cmd);
   test_chain(&jobs[0].td, jobs[0].cmd);
   test_dead_producer();
   test_publish_at_destroy();

   for (unsigned i = 2; i-- > 0;) {
      VkDevice device = jobs[i].td.device;
      DEVICE(DeviceWaitIdle);
      DEVICE(DestroySemaphore);
      DEVICE(DestroyCommandPool);
      DEVICE(DestroyImage);
      DEVICE(FreeMemory);
      DEVICE(DestroyDevice);
      VK(DeviceWaitIdle(device));
      DestroySemaphore(device, jobs[i].semaphore, NULL);
      DestroyCommandPool(device, pools[i], NULL);
      DestroyImage(device, images[i], NULL);
      FreeMemory(device, image_memory[i], NULL);
      CFRelease(jobs[i].timeline);
      if (i == 0 || !shared)
         DestroyDevice(device, NULL);
   }
}

static void
test_fork_child(PFN_vkGetInstanceProcAddr get, const char *when)
{
   fflush(stdout);
   pid_t child = fork();
   CHECK(child >= 0);
   if (!child) {
      alarm(60);
      VkInstance instance = VK_NULL_HANDLE;
      INSTANCE(CreateInstance);
      const char *instance_extensions[] = { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
         "VK_KHR_external_memory_capabilities" };
      VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .enabledExtensionCount = COUNT(instance_extensions), .ppEnabledExtensionNames = instance_extensions };
      VK(CreateInstance(&ici, NULL, &instance));
      INSTANCE(EnumeratePhysicalDevices);
      INSTANCE(GetDeviceProcAddr);
      INSTANCE(DestroyInstance);
      uint32_t devices = 1;
      VkPhysicalDevice gpu;
      VkResult listed = EnumeratePhysicalDevices(instance, &devices, &gpu);
      CHECK((listed == VK_SUCCESS || listed == VK_INCOMPLETE) && devices == 1);
      uint32_t queues;
      unsigned family = graphics_family(get, instance, gpu, &queues);
      VkDevice device = create_test_device(get, instance, gpu, family, 1);
      DEVICE(DestroyDevice);
      DestroyDevice(device, NULL);
      DestroyInstance(instance, NULL);
      _exit(0);
   }
   int status;
   CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
   printf("A child forked %s opened its own device\n", when);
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
   VkResult buffer_bound = test_buffer_on_iosurface(GetDeviceProcAddr, device, mem);
   CHECK(strncmp(props.deviceName, "V3D", 3) || buffer_bound != VK_SUCCESS);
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
   test_copy_source(GetDeviceProcAddr, device, queue, family, &memory, 0);
   test_copy_source(GetDeviceProcAddr, device, queue, family, &memory, 16384);
   test_fill(GetDeviceProcAddr, device, queue, family, &memory);
   test_offset_source(GetDeviceProcAddr, device, queue, family, &memory);
   DestroyDevice(device, NULL);
   test_timelines(get, instance, gpu, family, families[family].queueCount);
   puts("VK_PIE_iosurface passed, timeline 1 to 7 and 2048 red pixels");
   return true;
}

int
main(int argc, char **argv)
{
   program = argv[0];
   if (argc > 1 && !strcmp(argv[1], "--consumer"))
      return consume_pending();
   if (argc > 1 && !strcmp(argv[1], "--producer"))
      return produce_and_exit();
   if (argc > 1 && !strcmp(argv[1], "--publisher"))
      return publish_and_exit();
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
   test_fork_child(get, "while the GPU session was open");
   DestroyInstance(instance, NULL);
   test_fork_child(get, "after the GPU session closed");
   dlclose(loader);
   return 0;
}
