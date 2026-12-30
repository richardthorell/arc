#pragma once

#include <vulkan/vulkan.h>

namespace arc::render::vulkan::backend_detail
{
// Radiance must survive raster blending, compute resolves, filtering and capture.
// Test the complete path before selecting a wider format for any of its images.
inline constexpr VkFormatFeatureFlags hdr_color_features =
    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
    VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

[[nodiscard]] constexpr bool supports_full_range_hdr(VkFormatFeatureFlags features) noexcept
{
    return (features & hdr_color_features) == hdr_color_features;
}
} // namespace arc::render::vulkan::backend_detail
