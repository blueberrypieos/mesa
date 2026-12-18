/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef PIE_WSI_H
#define PIE_WSI_H

#include <vulkan/vulkan_core.h>

extern const VkBaseInStructure pie_wsi_import;

struct wsi_swapchain;
struct wsi_image_info;

VkResult pie_wsi_configure_image(const struct wsi_swapchain *chain,
                                 const VkSwapchainCreateInfoKHR *create,
                                 struct wsi_image_info *info);

#endif
