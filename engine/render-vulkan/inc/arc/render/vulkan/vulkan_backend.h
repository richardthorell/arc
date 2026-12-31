#pragma once

#include <arc/render/render_backend.h>

#include <vulkan/vulkan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#if defined(_WIN32)
#if defined(ARC_RENDER_VULKAN_BUILD)
#define ARC_RENDER_VULKAN_API __declspec(dllexport)
#else
#define ARC_RENDER_VULKAN_API __declspec(dllimport)
#endif
#else
#define ARC_RENDER_VULKAN_API __attribute__((visibility("default")))
#endif

namespace arc::render::vulkan
{

/**
 * @brief Create a presentation surface using the backend's initialized Vulkan procedure resolver.
 * @param instance Vulkan instance that owns the new surface.
 * @param get_instance_proc_address Procedure resolver initialized for @p instance.
 * @param surface Destination receiving the created surface.
 * @param user_data Platform data supplied through @ref vulkan_backend_config::surface_user_data.
 * @return `true` when @p surface contains a valid presentation surface.
 */
using vulkan_surface_create_fn = bool (*)(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_address,
                                          VkSurfaceKHR* surface, void* user_data);

enum class vulkan_frame_operation : std::uint8_t
{
    acquire,
    submit,
    present
};

/** Diagnostic fault injection. VK_SUCCESS executes the real operation; an error skips it. */
using vulkan_frame_fault_fn = VkResult (*)(vulkan_frame_operation operation, void* user_data);

/**
 * @brief Vulkan backend startup configuration.
 */
struct vulkan_backend_config
{
    bool enable_validation{};
    std::optional<std::uint32_t> adapter_index;
    bool force_disable_optional_features{};
    std::vector<std::string> instance_extensions;
    std::vector<std::string> device_extensions;
    vulkan_surface_create_fn create_surface{};
    void* surface_user_data{};
    viewport_output_type viewport_output{viewport_output_type::native_window};
    vulkan_frame_fault_fn frame_fault{};
    void* frame_fault_user_data{};
    /** Diagnostic compatibility override; radiance components above 65504 are unsupported. */
    bool force_half_precision_hdr{};
};

/**
 * @brief Return whether the Vulkan loader can be initialized.
 */
[[nodiscard]] ARC_RENDER_VULKAN_API bool vulkan_loader_available() noexcept;

/**
 * @brief Create the Vulkan render backend.
 */
[[nodiscard]] ARC_RENDER_VULKAN_API render_backend_create_result
create_vulkan_backend(const vulkan_backend_config& config = {});

} // namespace arc::render::vulkan
