#include <arc/render/vulkan/vulkan_backend.h>
#include <arc/render/primitives.h>
#include <arc/render/renderer.h>
#include <arc/math/constants.h>

#include "vulkan_sky_constants.h"
#include "vulkan_hdr_format.h"
#include "vulkan_pick_utils.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <limits>

namespace
{

void require_terrain_frame_submission(arc::render::renderer& renderer)
{
    renderer.resize_viewport(64u, 64u);
    const auto mesh = renderer.create_mesh(arc::render::make_plane_mesh(16.0f));
    arc::render::texture_data texture;
    texture.name = "Vulkan upload batch smoke";
    texture.width = 2;
    texture.height = 2;
    texture.format = arc::render::texture_format::rgba8_srgb;
    texture.pixels.assign(16, std::byte{0x7f});
    const auto texture_handle = renderer.create_texture(std::move(texture));

    arc::render::material_descriptor terrain;
    terrain.name = "Vulkan terrain sampler smoke";
    terrain.domain = arc::render::material_domain::terrain;
    terrain.base_color_texture = texture_handle;
    const auto material = renderer.create_material(std::move(terrain));

    arc::render::render_event_buffer events;
    arc::render::render_event_writer writer(events);
    const auto identity = arc::math::identity<float, 4>();
    writer.draw_mesh(mesh, material, identity, identity, "terrain sampler smoke");
    renderer.frame_queue().submit(std::move(events));

    const auto submitted = renderer.render_frame(
        1u, arc::render::make_scene_draw_graph("vulkan terrain smoke", arc::render::render_path::deferred));
    REQUIRE(submitted.has_value());
}

bool reject_test_surface(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc_address, VkSurfaceKHR*,
                         void* user_data)
{
    auto& resolver_was_usable = *static_cast<bool*>(user_data);
    resolver_was_usable = instance != VK_NULL_HANDLE && get_instance_proc_address != nullptr &&
                          get_instance_proc_address(instance, "vkDestroyInstance") != nullptr;
    return false;
}

} // namespace

TEST_CASE("Vulkan picking maps output pixels to dynamic-resolution ObjectID pixels")
{
    using arc::render::vulkan::detail::map_output_pixel_to_render_pixel;

    STATIC_REQUIRE(map_output_pixel_to_render_pixel(0, 1920, 1286) == 0);
    STATIC_REQUIRE(map_output_pixel_to_render_pixel(960, 1920, 1286) == 643);
    STATIC_REQUIRE(map_output_pixel_to_render_pixel(1919, 1920, 1286) == 1285);
    STATIC_REQUIRE(map_output_pixel_to_render_pixel(799, 800, 800) == 799);
    STATIC_REQUIRE(map_output_pixel_to_render_pixel(10, 0, 800) == 0);
    STATIC_REQUIRE(map_output_pixel_to_render_pixel(10, 800, 0) == 0);
}

TEST_CASE("Vulkan sky settings use the portable 128-byte push constant layout")
{
    using namespace arc::render;
    using namespace arc::render::vulkan::detail;

    STATIC_REQUIRE(sizeof(sky_push_constants) == vulkan_minimum_push_constant_bytes);

    const auto sun = pack_sun_settings_bits(32.0f, 5.0f);
    REQUIRE((sun & 0xffffu) == 0xffffu);
    REQUIRE(((sun >> 16u) & 0xffffu) == 0xffffu);

    const auto moon = pack_moon_settings_bits(1.0f, 8.0f, 5.0f, true);
    REQUIRE((moon & 0x3ffu) == 0x3ffu);
    REQUIRE(((moon >> 10u) & 0x3ffu) == 0x3ffu);
    REQUIRE(((moon >> 20u) & 0x3ffu) == 0x3ffu);
    REQUIRE((moon & (1u << 30u)) != 0u);

    const auto sky = pack_sky_settings_bits(sky_source_mode::solid_color, 1.0f, 16.0f);
    REQUIRE((sky & 0x3u) == static_cast<std::uint32_t>(sky_source_mode::solid_color));
    REQUIRE(((sky >> 2u) & 0x3ffu) == 0x3ffu);
    REQUIRE(((sky >> 12u) & 0xfffu) == 0xfffu);
}

TEST_CASE("Vulkan sky settings clamp invalid values and build camera constants")
{
    using namespace arc::render;
    using namespace arc::render::vulkan::detail;

    REQUIRE(pack_sun_settings_bits(-1.0f, std::numeric_limits<float>::infinity()) == 0u);
    REQUIRE((pack_moon_settings_bits(-1.0f, -1.0f, -1.0f, false) & 0x7fffffffu) == 0u);

    world_environment_data environment;
    environment.source = sky_source_mode::hdri;
    environment.hdri_rotation_degrees = 180.0f;
    environment.radiance_intensity = 2.0f;
    environment.atmosphere.exposure = 3.0f;
    environment.clouds.enabled = true;
    environment.clouds.cumulus.enabled = true;
    environment.clouds.cumulus.coverage = 2.0f;
    environment.clouds.cumulus.density = -1.0f;
    render_camera camera;
    camera.projection = arc::math::identity<float, 4>();
    const auto constants = build_sky_push_constants(environment, camera, 1920, 1080, false);
    REQUIRE(constants.camera_up_aspect[3] == Catch::Approx(1920.0f / 1080.0f));
    REQUIRE(constants.atmosphere[0] == Catch::Approx(arc::math::pi<float>));
    REQUIRE(constants.atmosphere[3] == 2.0f);
    REQUIRE(constants.cumulus[0] == 1.0f);
    REQUIRE(constants.cumulus[1] == 0.0f);
    REQUIRE(constants.cirrus[0] == 0.0f);
    environment.source = sky_source_mode::physical_atmosphere;
    REQUIRE(build_sky_push_constants(environment, camera, 1920, 1080, false).atmosphere[3] == 36000.0f);
}

TEST_CASE("Vulkan loader availability can be queried")
{
    (void)arc::render::vulkan::vulkan_loader_available();
    SUCCEED("Vulkan loader query completed");
}

TEST_CASE("Vulkan backend creation either succeeds or reports a reason")
{
    auto result = arc::render::vulkan::create_vulkan_backend();
    if (result)
    {
        arc::render::renderer renderer;
        REQUIRE(result.value()->type() == arc::render::render_backend_type::vulkan);
        const auto capabilities = result.value()->capabilities();
        REQUIRE(capabilities.api_major >= 1);
        REQUIRE((capabilities.api_major > 1 || capabilities.api_minor >= 2));
        REQUIRE_FALSE(capabilities.adapter_name.empty());
        REQUIRE(capabilities.graphics_queue);
        REQUIRE(capabilities.compute_queue);
        REQUIRE(capabilities.dynamic_rendering);
        REQUIRE(capabilities.max_color_attachments >= 5);
        renderer.set_backend(std::move(result).value());
        require_terrain_frame_submission(renderer);
    }
    else
    {
        REQUIRE_FALSE(result.error().message.empty());
    }
}

TEST_CASE("Vulkan directional VSM allocation preserves explicit conventional fallback")
{
    using namespace arc::render;
    auto created = vulkan::create_vulkan_backend();
    if (!created)
    {
        SKIP("Vulkan adapter unavailable: " << created.error().message);
    }
    auto& backend = *created.value();
    const auto& caps = backend.capabilities();
    REQUIRE_FALSE(caps.virtual_shadow_lights.point);
    REQUIRE_FALSE(caps.virtual_shadow_lights.spot);
    REQUIRE_FALSE(caps.virtual_shadow_virtual_geometry);
    auto config = resolve_render_config({.quality = render_quality_tier::ultra}, caps);
    if (!caps.virtual_shadow_lights.directional)
    {
        REQUIRE_FALSE(config.features.virtual_shadow_maps);
        backend.configure(config);
        REQUIRE_FALSE(backend.last_frame_profile().configuration.features.virtual_shadow_lights.any());
        return;
    }
    REQUIRE(config.features.virtual_shadow_maps);
    config.virtual_shadow_pool = resolve_virtual_shadow_physical_pool(1024u * 1024u, caps.max_texture_dimension_2d,
                                                                      caps.virtual_shadow_depth_formats);
    config.virtual_shadow_request_capacity = 64;
    config.virtual_shadow_page_render_budget = 4;
    config.virtual_shadow_caster_capacity_per_page = 16;
    backend.configure(config);
    REQUIRE(backend.last_frame_profile().configuration.features.virtual_shadow_lights.directional);
    // An invalid resolved allocation contract must never leave the sampling path enabled.
    config.virtual_shadow_pool = {};
    backend.configure(config);
    const auto failed = backend.last_frame_profile().configuration;
    CHECK_FALSE(failed.features.virtual_shadow_maps);
    CHECK_FALSE(failed.features.virtual_shadow_lights.any());
    CHECK_FALSE(failed.fallback_reasons.empty());
}

TEST_CASE("Vulkan surface callbacks receive the backend instance procedure resolver")
{
    if (!arc::render::vulkan::vulkan_loader_available())
    {
        SUCCEED("Vulkan loader is unavailable");
        return;
    }

    bool resolver_was_usable{};
    arc::render::vulkan::vulkan_backend_config config{};
    config.create_surface = reject_test_surface;
    config.surface_user_data = &resolver_was_usable;
    const auto result = arc::render::vulkan::create_vulkan_backend(config);
    REQUIRE_FALSE(result.has_value());
    if (result.error().code == arc::render::render_backend_create_error_code::instance_creation_failed)
    {
        SUCCEED("Vulkan loader is present but no test instance can be created on this runner");
        return;
    }
    REQUIRE(result.error().code == arc::render::render_backend_create_error_code::surface_creation_failed);
    REQUIRE(resolver_was_usable);
}

TEST_CASE("Vulkan compatibility override leaves optional device paths disabled")
{
    arc::render::vulkan::vulkan_backend_config config{};
    config.force_disable_optional_features = true;
    auto result = arc::render::vulkan::create_vulkan_backend(config);
    if (result)
    {
        arc::render::renderer renderer({.force_disable_optional_features = true});
        renderer.set_backend(std::move(result).value());
        REQUIRE_FALSE(renderer.resolved_config().features.synchronization2);
        REQUIRE_FALSE(renderer.resolved_config().features.timeline_semaphores);
        REQUIRE_FALSE(renderer.resolved_config().features.descriptor_indexing);
        require_terrain_frame_submission(renderer);
    }
    else
    {
        REQUIRE_FALSE(result.error().message.empty());
    }
}

TEST_CASE("Full range HDR requires every format operation used by the radiance path", "[hdr]")
{
    using namespace arc::render::vulkan::backend_detail;
    REQUIRE(supports_full_range_hdr(hdr_color_features));
    REQUIRE_FALSE(supports_full_range_hdr(0));
    for (const auto feature :
         {VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,
          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
          VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, VK_FORMAT_FEATURE_TRANSFER_SRC_BIT, VK_FORMAT_FEATURE_TRANSFER_DST_BIT})
        REQUIRE_FALSE(supports_full_range_hdr(hdr_color_features & ~feature));
}
