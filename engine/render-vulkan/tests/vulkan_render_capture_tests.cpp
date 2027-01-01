#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <arc/render/vulkan/vulkan_backend.h>
#include <arc/render/render.h>
#include <arc/render/primitives.h>
#include <arc/render/cooked_material_texture_bindings.h>
#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
#include <arc/render_tools/render_tools.h>
#endif

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>

namespace
{
using namespace arc::render;

struct capture_fixture
{
    HWND window{};
    renderer service;
    render_world_packet world;
    std::uint64_t frame{};
    std::uint32_t extent{64};
    bool fault_armed{};
    vulkan::vulkan_frame_operation fault_operation{};
    VkResult fault_result{VK_SUCCESS};

    static bool create_surface(VkInstance instance, PFN_vkGetInstanceProcAddr resolver, VkSurfaceKHR* surface,
                               void* user)
    {
        const auto create =
            reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(resolver(instance, "vkCreateWin32SurfaceKHR"));
        VkWin32SurfaceCreateInfoKHR info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
        info.hinstance = GetModuleHandleW(nullptr);
        info.hwnd = static_cast<HWND>(user);
        return create && create(instance, &info, nullptr, surface) == VK_SUCCESS;
    }

    explicit capture_fixture(bool gpu_driven = false, anti_aliasing_method aa = anti_aliasing_method::taa,
                             render_quality_tier quality = render_quality_tier::medium, bool half_precision = false,
                             temporal_settings temporal = {})
        : service(renderer_config{.quality = quality,
                                  .path = render_path::deferred,
                                  .anti_aliasing = aa,
                                  .temporal = temporal,
                                  .force_disable_gpu_driven = !gpu_driven})
    {
        window = CreateWindowExW(0, L"STATIC", L"ARC graphics regression", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr,
                                 GetModuleHandleW(nullptr), nullptr);
        REQUIRE(window != nullptr);
        vulkan::vulkan_backend_config config;
        config.enable_validation = true;
        config.force_half_precision_hdr = half_precision;
        config.instance_extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
        config.create_surface = create_surface;
        config.surface_user_data = window;
        config.frame_fault = [](vulkan::vulkan_frame_operation operation, void* user)
        {
            auto& fixture = *static_cast<capture_fixture*>(user);
            if (!fixture.fault_armed || operation != fixture.fault_operation) return VK_SUCCESS;
            fixture.fault_armed = false;
            return fixture.fault_result;
        };
        config.frame_fault_user_data = this;
        auto created = vulkan::create_vulkan_backend(config);
        if (!created)
        {
            DestroyWindow(window);
            window = nullptr;
            SKIP("Vulkan presentation adapter unavailable: " << created.error().message);
        }
        service.set_backend(std::move(created).value());
        REQUIRE(service.resolved_config().path == render_path::deferred);
        world.shadows_enabled = false;
        world.camera.exposure.mode = exposure_mode::manual;
        world.camera.exposure.manual_ev100 = 0.0f;
        mesh_data mesh;
        mesh.vertices.resize(3);
        const float positions[3][3]{{-0.35f, -0.7f, 0.5f}, {0.35f, -0.7f, 0.5f}, {0.0f, 0.7f, 0.5f}};
        for (std::size_t i = 0; i < 3; ++i)
        {
            std::copy_n(positions[i], 3, mesh.vertices[i].position);
            mesh.vertices[i].normal[0] = mesh.vertices[i].normal[1] = std::sqrt(0.5f);
        }
        mesh.skin_vertices.resize(3);
        mesh.indices = {0, 1, 2};
        render_item item;
        item.mesh = service.create_mesh(std::move(mesh));
        item.material = service.create_material(material_descriptor{});
        item.object_id = make_render_object_id(41, 1);
        item.world_bounds = {{-1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        world.items.push_back(item);
    }

    ~capture_fixture()
    {
        service.set_backend(nullptr);
        if (window) DestroyWindow(window);
    }

    void submit(float delta)
    {
        service.resize_viewport(extent, extent);
        world.viewport_width = world.viewport_height = extent;
        world.camera.output_width = world.camera.render_width = extent;
        world.camera.output_height = world.camera.render_height = extent;
        prepare_render_world(world, {.enable_frustum_culling = false});
        render_event_buffer events;
        render_event_writer(events).render_world(std::make_shared<const render_world_packet>(world));
        service.frame_queue().submit(std::move(events));
        REQUIRE(service.render_frame(++frame, make_scene_draw_graph("regression", service.resolved_config(), false),
                                     delta));
    }

    void render(float delta)
    {
        submit(delta);
        const auto presented = service.backend()->present_surface_frame(extent, extent);
        INFO((presented.has_value() ? "presented" : presented.error().message));
        REQUIRE(presented);
        const auto profile = service.backend()->last_frame_profile();
        REQUIRE(profile.validation_enabled);
        REQUIRE(profile.validation_error_count == 0);
    }

    render_frame_capture_result capture(float delta = 0.0f, bool hdr_only = false,
                                        std::vector<render_capture_channel> channels = {})
    {
        const auto id = frame + 1;
        if (channels.empty())
            channels =
                hdr_only
                    ? std::vector{render_capture_channel::scene_color}
                    : std::vector{render_capture_channel::output_color,       render_capture_channel::scene_color,
                                  render_capture_channel::linear_depth,       render_capture_channel::world_normal,
                                  render_capture_channel::object_id,          render_capture_channel::motion_vectors,
                                  render_capture_channel::temporal_confidence};
        service.request_frame_capture({id, channels});
        render(delta);
        for (unsigned attempt = 0; attempt < 8; ++attempt)
        {
            const auto result = service.last_frame_capture();
            if (result.available && result.capture_id == id)
            {
                REQUIRE(result.succeeded);
                REQUIRE(result.images.size() == channels.size());
                if (service.backend()->capabilities().full_range_hdr)
                    REQUIRE(result.diagnostics.empty());
                else
                {
                    REQUIRE(result.diagnostics.size() == 1);
                    REQUIRE(result.diagnostics[0].find("Full-range HDR unavailable") != std::string::npos);
                }
                REQUIRE(result.builtin_shader_bundle.size() == 64);
                REQUIRE(result.profile.frame_index == result.frame_index);
                REQUIRE(result.exposure_valid);
                return result;
            }
            render(0.0f);
        }
        FAIL("GPU capture did not complete within eight presented frames");
        return {};
    }
};

const render_capture_image& channel(const render_frame_capture_result& capture, render_capture_channel requested)
{
    const auto found = std::find_if(capture.images.begin(), capture.images.end(),
                                    [&](const auto& image) { return image.channel == requested; });
    REQUIRE(found != capture.images.end());
    return *found;
}

float half(const std::byte* bytes)
{
    std::uint16_t bits;
    std::memcpy(&bits, bytes, sizeof(bits));
    const auto exponent = (bits >> 10u) & 31u;
    REQUIRE(exponent != 31u); // Every sampled HDR/normal/motion component must be finite.
    float value = exponent ? std::ldexp(1.0f + (bits & 1023u) / 1024.0f, static_cast<int>(exponent) - 15)
                           : std::ldexp(static_cast<float>(bits & 1023u), -24);
    return (bits & 32768u) ? -value : value;
}

arc::math::vector3f hdr_pixel(const render_frame_capture_result& capture, std::size_t pixel,
                              render_capture_channel requested = render_capture_channel::scene_color)
{
    const auto& image = channel(capture, requested);
    REQUIRE(pixel < static_cast<std::size_t>(image.width) * image.height);
    if (image.format == render_capture_format::rgba32_float)
    {
        std::array<float, 4> rgba;
        std::memcpy(rgba.data(), image.data.data() + pixel * sizeof(rgba), sizeof(rgba));
        for (const float component : rgba)
            REQUIRE(std::isfinite(component));
        return {rgba[0], rgba[1], rgba[2]};
    }
    REQUIRE(image.format == render_capture_format::rgba16_float);
    return {half(image.data.data() + pixel * 8), half(image.data.data() + pixel * 8 + 2),
            half(image.data.data() + pixel * 8 + 4)};
}

std::vector<std::size_t> object_pixels(const render_frame_capture_result& capture)
{
    const auto& ids = channel(capture, render_capture_channel::object_id);
    std::vector<std::size_t> result;
    for (std::size_t i = 0; i < ids.data.size() / 4; ++i)
    {
        std::uint32_t id;
        std::memcpy(&id, ids.data.data() + i * 4, 4);
        if (id == 42u) result.push_back(i);
    }
    REQUIRE(result.size() > 100);
    return result;
}

#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
material_descriptor compile_capture_material(material_descriptor material, const std::string& source,
                                             material_pass pass = material_pass::gbuffer)
{
    tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is required for compiled material capture coverage");
    const auto evaluator = tools::make_custom_material_evaluator(source);
    REQUIRE(evaluator);
    const auto generated = tools::generate_material_pass_slang(evaluator.value(), material, pass);
    REQUIRE(generated);
    shader_compile_request request{.source_path = "graphics-correctness.generated.slang",
                                   .source_override = generated.value().source,
                                   .entry_point = generated.value().entry_point,
                                   .profile = "spirv_1_5",
                                   .domain = shader_domain::surface,
                                   .stage = shader_stage::fragment,
                                   .target = shader_target::spirv,
                                   .required_passes = {pass}};
    auto compiled = compiler.compile(request);
    INFO((compiled.has_value() ? "compiled" : compiled.error().message));
    REQUIRE(compiled);
    auto program = std::make_shared<material_runtime_program>();
    program->passes.push_back({pass, generated.value().permutation, std::move(compiled).value()});
    material.runtime_program = std::move(program);
    return material;
}
material_descriptor compiled_material(bool view_normal = false)
{
    return compile_capture_material({}, view_normal
                                            ? "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { return "
                                              "arcDefaultSurface(normalize(input.viewWS)); }"
                                            : "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { return "
                                              "arcDefaultSurface(input.normalWS); }");
}

void area_receiver(capture_fixture& fixture)
{
    mesh_data mesh;
    mesh.vertices.resize(4);
    const float positions[4][3]{{-1.0f, -1.0f, 0.5f}, {1.0f, -1.0f, 0.5f}, {1.0f, 1.0f, 0.5f}, {-1.0f, 1.0f, 0.5f}};
    for (std::size_t i = 0; i < 4; ++i)
    {
        std::copy_n(positions[i], 3, mesh.vertices[i].position);
        mesh.vertices[i].normal[2] = 1.0f;
        mesh.vertices[i].tangent[0] = mesh.vertices[i].tangent[3] = 1.0f;
    }
    mesh.indices = {0, 1, 2, 0, 2, 3};
    fixture.world.items[0].mesh = fixture.service.create_mesh(std::move(mesh));
    fixture.world.camera.position = {0.0f, 0.0f, 3.0f};
    fixture.world.environment.enabled = true;
    fixture.world.environment.affect_lighting = true;
    fixture.world.environment.lighting.enabled = true;
    fixture.world.environment.lighting.constant_color = {0.0f, 0.0f, 0.0f};
    fixture.world.environment.lighting.diffuse_intensity = 0.0f;
    fixture.world.environment.lighting.specular_intensity = 0.0f;
    fixture.world.environment.lighting.source = environment_lighting_source_mode::constant_color;
    fixture.world.area_lights = {{.position = {0.0f, 0.0f, 1.5f},
                                  .direction = {0.0f, 0.0f, -1.0f},
                                  .intensity = 1.0f,
                                  .width = 1.0f,
                                  .height = 0.25f,
                                  .intensity_unit = light_intensity_unit::nit}};
}

material_descriptor area_material(float roughness, float metallic, bool compiled_forward,
                                  material_alpha_mode alpha_mode = material_alpha_mode::opaque)
{
    material_descriptor material;
    material.base_color = {0.8f, 0.8f, 0.8f, 1.0f};
    material.roughness = roughness;
    material.metallic = metallic;
    material.alpha_mode = alpha_mode;
    if (!compiled_forward) return material;
    material.render_path = material_render_path::clustered_forward;
    material.deferred_compatible = false;
    std::ostringstream evaluator;
    evaluator << "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                 "ArcSurfaceData s = arcDefaultSurface(input.normalWS); s.roughness = "
              << roughness << "; s.metallic = " << metallic << "; return s; }";
    return compile_capture_material(material, evaluator.str(), material_pass::forward);
}

std::vector<float> area_pixels(capture_fixture& fixture, bool compiled_forward, unsigned compiled_draws = 1u)
{
    const auto captured = fixture.capture(0.0f, true);
    CHECK(captured.profile.configuration.path == render_path::deferred);
    REQUIRE(captured.profile.compiled_forward_draws == (compiled_forward ? compiled_draws : 0u));
    CHECK(captured.profile.compiled_gbuffer_draws == 0u);
    const auto& hdr = channel(captured, render_capture_channel::scene_color);
    std::vector<float> result;
    for (std::size_t index = 0; index < static_cast<std::size_t>(hdr.width) * hdr.height; ++index)
    {
        const auto rgb = hdr_pixel(captured, index);
        const float red = rgb[0];
        CHECK(red >= 0.0f);
        CHECK(rgb[1] == Catch::Approx(red).margin(0.002f));
        CHECK(rgb[2] == Catch::Approx(red).margin(0.002f));
        result.push_back(red);
    }
    return result;
}

#endif
} // namespace

TEST_CASE("Vulkan CPU API timings and triangle submissions reset each frame", "[gpu][capture][profile]")
{
    capture_fixture fixture;
    fixture.render(1.0f / 60.0f);
    auto profile = fixture.service.backend()->last_frame_profile();
    REQUIRE(profile.cpu.available);
    CHECK(profile.submitted_conventional_triangles == 1);
    CHECK(profile.cpu.acquire_ms >= 0.0);
    CHECK(profile.cpu.frame_fence_wait_ms >= 0.0);
    CHECK(profile.cpu.submission_resource_wait_ms >= 0.0);
    CHECK(profile.cpu.queue_submit_ms >= 0.0);
    CHECK(profile.cpu.queue_present_ms >= 0.0);

    fixture.world.items.clear();
    fixture.render(1.0f / 60.0f);
    profile = fixture.service.backend()->last_frame_profile();
    CHECK(profile.submitted_conventional_triangles == 0);
    CHECK(profile.cpu.compiled_pipeline_creation_ms == 0.0);
    // A minimized surface performs no acquire, fence wait or queue operations.
    REQUIRE(fixture.service.backend()->present_surface_frame(0, 0));
    profile = fixture.service.backend()->last_frame_profile();
    CHECK(profile.cpu.acquire_ms == 0.0);
    CHECK(profile.cpu.frame_fence_wait_ms == 0.0);
    CHECK(profile.cpu.queue_submit_ms == 0.0);
    CHECK(profile.cpu.queue_present_ms == 0.0);
}

TEST_CASE("Vulkan capture queries retain complete snapshots during presentation", "[gpu][capture]")
{
    capture_fixture fixture;
    fixture.extent = 256;
    const auto first = fixture.capture();
    auto* backend = fixture.service.backend();
    std::atomic<unsigned> reads{};
    std::atomic<bool> consistent{true};
    std::jthread reader(
        [&](std::stop_token stop)
        {
            std::uint64_t previous{};
            while (!stop.stop_requested())
            {
                const auto result = backend->last_frame_capture();
                const auto profile = backend->last_frame_profile();
                bool valid = result.available && result.succeeded && result.capture_id >= previous &&
                             result.profile.frame_index == result.frame_index &&
                             result.images.size() == first.images.size() && profile.validation_error_count == 0;
                if (valid)
                    for (std::size_t index = 0; index < result.images.size(); ++index)
                    {
                        const auto& image = result.images[index];
                        const auto& expected = first.images[index];
                        valid = valid && image.channel == expected.channel && image.width == expected.width &&
                                image.height == expected.height && image.data.size() == expected.data.size();
                    }
                if (!valid) consistent.store(false);
                previous = result.capture_id;
                ++reads;
            }
        });
    while (reads.load() == 0)
        std::this_thread::yield();
    for (unsigned iteration = 0; iteration < 12; ++iteration)
        REQUIRE(fixture.capture().capture_id > first.capture_id);
    reader.request_stop();
    reader.join();
    CHECK(reads.load() > 1);
    CHECK(consistent.load());
}

TEST_CASE("Vulkan captures reset temporal history on first frame resize cut and world replacement", "[gpu][capture]")
{
    capture_fixture fixture;
    const auto check_reset = [](const auto& result)
    {
        CHECK_FALSE(result.profile.temporal.history_valid);
        const auto& confidence = channel(result, render_capture_channel::temporal_confidence);
        CHECK(std::all_of(confidence.data.begin(), confidence.data.end(),
                          [](auto value) { return value == std::byte{}; }));
        const auto& hdr = channel(result, render_capture_channel::scene_color);
        for (std::size_t i = 0; i < static_cast<std::size_t>(hdr.width) * hdr.height; ++i)
            (void)hdr_pixel(result, i);
    };
    check_reset(fixture.capture());
    CHECK(fixture.capture().profile.temporal.history_valid);
    ++fixture.world.world_epoch;
    check_reset(fixture.capture());
    fixture.world.camera.position[0] = 20.0f;
    check_reset(fixture.capture());
    fixture.extent = 80;
    SetWindowPos(fixture.window, nullptr, 0, 0, 80, 80, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    check_reset(fixture.capture());
    ++fixture.world.render_view_id;
    check_reset(fixture.capture());
    --fixture.world.render_view_id;
    check_reset(fixture.capture());
}

TEST_CASE("Vulkan conventional and GPU scene normals agree under nonuniform and mirrored scaling", "[gpu][capture]")
{
    for (const bool gpu_driven : {false, true})
    {
        capture_fixture fixture(gpu_driven);
        for (const float scale : {2.0f, -2.0f})
        {
            fixture.world.items[0].model(0, 0) = scale;
            const auto captured = fixture.capture();
            if (gpu_driven)
            {
                REQUIRE(captured.profile.gpu_scene.enabled);
                REQUIRE(captured.profile.gpu_scene.binding_model == gpu_resource_binding_model::bindless);
                REQUIRE(captured.profile.gpu_scene.submission == gpu_submission_path::indirect_count);
                REQUIRE(captured.profile.gpu_scene.fallback_reason.empty());
            }
            const auto& normals = channel(captured, render_capture_channel::world_normal);
            for (const auto i : object_pixels(captured))
            {
                CHECK(half(normals.data.data() + i * 8) * 2.0f - 1.0f ==
                      Catch::Approx(std::copysign(1.0f / std::sqrt(5.0f), scale)).margin(0.003f));
                CHECK(half(normals.data.data() + i * 8 + 2) * 2.0f - 1.0f ==
                      Catch::Approx(2.0f / std::sqrt(5.0f)).margin(0.003f));
            }
        }
        // Collapsing Z preserves this XY triangle but makes the model singular.
        fixture.world.items[0].model(0, 0) = 1.0f;
        fixture.world.items[0].model(2, 2) = 0.0f;
        const auto singular = fixture.capture();
        const auto& singular_normals = channel(singular, render_capture_channel::world_normal);
        for (const auto i : object_pixels(singular))
            CHECK(half(singular_normals.data.data() + i * 8) * 2.0f - 1.0f ==
                  Catch::Approx(std::sqrt(0.5f)).margin(0.003f));

        texture_data normal_map;
        normal_map.width = normal_map.height = 1;
        normal_map.format = texture_format::rgba8_unorm;
        normal_map.color_space = texture_color_space::linear;
        normal_map.semantic = texture_semantic::normal;
        normal_map.pixels = {std::byte{128}, std::byte{255}, std::byte{128}, std::byte{255}};
        material_descriptor mapped;
        mapped.normal_texture = fixture.service.create_texture(std::move(normal_map));
        fixture.world.items[0].material = fixture.service.create_material(mapped);
        fixture.world.items[0].model(2, 2) = 1.0f;
        for (const float scale : {2.0f, -2.0f})
        {
            fixture.world.items[0].model(0, 0) = scale;
            const auto captured = fixture.capture();
            const auto& normals = channel(captured, render_capture_channel::world_normal);
            for (const auto i : object_pixels(captured))
                CHECK(half(normals.data.data() + i * 8 + 4) * 2.0f - 1.0f == Catch::Approx(-1.0f).margin(0.003f));
        }
    }
}

TEST_CASE("Vulkan skinned motion includes deformation with stationary camera and model", "[gpu][capture]")
{
    for (const bool gpu_driven : {false, true})
    {
        capture_fixture fixture(gpu_driven);
        skin_palette_data palette;
        palette.current = {arc::math::identity<float, 4>()};
        palette.previous = palette.current;
        palette.current[0](0, 3) = 0.2f;
        palette.current[0](1, 3) = 0.2f;
        fixture.world.items[0].skin_matrices = fixture.service.create_skin_palette(palette);
        fixture.world.items[0].skin_joint_count = 1;
        (void)fixture.capture();
        const auto captured = fixture.capture();
        const auto& motion = channel(captured, render_capture_channel::motion_vectors);
        for (const auto i : object_pixels(captured))
        {
            CHECK(half(motion.data.data() + i * 4) == Catch::Approx(0.1f).margin(0.02f));
            CHECK(half(motion.data.data() + i * 4 + 2) == Catch::Approx(-0.1f).margin(0.02f));
        }
    }
}

#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
TEST_CASE("Vulkan compiled cutouts retain graph opacity in shadow passes", "[gpu][capture][materials][shadows]")
{
    material_descriptor cutout;
    cutout.alpha_mode = material_alpha_mode::masked;
    const std::string evaluator = "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                                  "ArcSurfaceData s = arcDefaultSurface(input.normalWS); "
                                  "s.opacity = input.positionWS.x > 0 ? 1 : 0; s.alphaCutoff = 0.5; return s; }";
    cutout = compile_capture_material(cutout, evaluator);
    const auto shadow = compile_capture_material(cutout, evaluator, material_pass::shadow);
    auto program = std::make_shared<material_runtime_program>(*cutout.runtime_program);
    program->passes.push_back(shadow.runtime_program->passes.front());
    cutout.runtime_program = program;

    for (const auto kind : {shadow_light_kind::directional, shadow_light_kind::spot, shadow_light_kind::point})
    {
        CAPTURE(kind);
        capture_fixture fixture(false, anti_aliasing_method::disabled);
        area_receiver(fixture);
        fixture.world.area_lights.clear();
        fixture.world.shadows_enabled = true;
        const shadow_settings settings{.enabled = true,
                                       .resolution = 1024,
                                       .bias = 0.0f,
                                       .normal_bias = 0.0f,
                                       .strength = 1.0f,
                                       .filter = shadow_filter::none,
                                       .contact_shadows = false,
                                       .cache_mode = shadow_cache_mode::always_update,
                                       .map_method = shadow_map_method::conventional};
        if (kind == shadow_light_kind::directional)
            fixture.world.directional_lights = {
                {.direction = {0, 0, -1}, .intensity = 10, .casts_shadows = true, .shadow = settings}};
        else if (kind == shadow_light_kind::spot)
            fixture.world.spot_lights = {{.object_id = make_render_object_id(70, 1),
                                          .position = {0, 0, 3},
                                          .direction = {0, 0, -1},
                                          .intensity = 100,
                                          .range = 10,
                                          .inner_angle = 0.8f,
                                          .outer_angle = 1.0f,
                                          .casts_shadows = true,
                                          .intensity_unit = light_intensity_unit::candela,
                                          .shadow = settings}};
        else
            fixture.world.point_lights = {{.object_id = make_render_object_id(70, 1),
                                           .position = {0, 0, 3},
                                           .intensity = 100,
                                           .range = 10,
                                           .casts_shadows = true,
                                           .intensity_unit = light_intensity_unit::candela,
                                           .shadow = settings}};

        fixture.world.items[0].casts_shadows = false;
        auto caster = fixture.world.items[0];
        caster.object_id = make_render_object_id(42, 1);
        caster.material = fixture.service.create_material(cutout);
        // Behind the receiver in the identity camera, but between it and the light.
        caster.model(2, 3) = 0.3f;
        caster.world_bounds = {{-1, -1, 0.8f}, {1, 1, 0.8f}};
        fixture.world.items.push_back(caster);
        const auto unshadowed = fixture.capture(0, true);
        fixture.world.items[1].casts_shadows = true;
        const auto shadowed = fixture.capture(0, true);
        for (const auto x : {24u, 40u})
        {
            const auto pixel = 32u * 64u + x;
            const auto lit = hdr_pixel(unshadowed, pixel)[0];
            const auto actual = hdr_pixel(shadowed, pixel)[0];
            CAPTURE(x, lit, actual);
            REQUIRE(lit > 0.01f);
            if (x < 32u)
                CHECK(actual == Catch::Approx(lit).epsilon(0.03f));
            else
                CHECK(actual < lit * 0.2f);
        }
        // Both pipelines remain cached across frames rather than invalidating one another.
        const auto warm = fixture.capture(0, true);
        CHECK(warm.profile.compiled_material_pipeline_creations == 0);
    }
}

TEST_CASE("Vulkan compiled cutouts preserve color and depth through holes", "[gpu][capture][materials]")
{
    for (const bool foreground_first : {false, true})
    {
        CAPTURE(foreground_first);
        capture_fixture fixture(false, anti_aliasing_method::disabled);
        area_receiver(fixture);
        material_descriptor cutout;
        cutout.alpha_mode = material_alpha_mode::masked;
        cutout =
            compile_capture_material(cutout, "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                                             "ArcSurfaceData s = arcDefaultSurface(input.normalWS); "
                                             "s.baseColor = float3(0,1,0); s.opacity = input.positionWS.x > 0 ? 1 : 0; "
                                             "s.alphaCutoff = 0.5; return s; }");
        const auto background = compile_capture_material(
            {}, "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                "ArcSurfaceData s = arcDefaultSurface(input.normalWS); s.baseColor = float3(1,0,0); return s; }");
        auto front = fixture.world.items[0];
        front.model(2, 3) = -0.2f;
        front.material = fixture.service.create_material(cutout);
        auto back = fixture.world.items[0];
        back.model(2, 3) = 0.2f;
        back.object_id = make_render_object_id(42, 1);
        back.material = fixture.service.create_material(background);
        fixture.world.items = foreground_first ? std::vector{front, back} : std::vector{back, front};
        const auto result = fixture.capture(0, false,
                                            {render_capture_channel::base_color, render_capture_channel::linear_depth,
                                             render_capture_channel::object_id});
        REQUIRE(result.profile.compiled_gbuffer_draws == 2);
        const auto& ids = channel(result, render_capture_channel::object_id);
        const auto& depth = channel(result, render_capture_channel::linear_depth);
        for (const auto x : {16u, 48u})
        {
            const auto pixel = 32u * 64u + x;
            std::uint32_t id;
            std::memcpy(&id, ids.data.data() + pixel * sizeof(id), sizeof(id));
            float z;
            std::memcpy(&z, depth.data.data() + pixel * sizeof(z), sizeof(z));
            CHECK(id == (x < 32u ? 43u : 42u));
            CHECK(z == Catch::Approx(x < 32u ? 0.7f : 0.3f).margin(0.001f));
            const auto color = hdr_pixel(result, pixel, render_capture_channel::base_color);
            CHECK(color[0] == Catch::Approx(x < 32u ? 1.0f : 0.0f).margin(0.001f));
            CHECK(color[1] == Catch::Approx(x < 32u ? 0.0f : 1.0f).margin(0.001f));
        }
    }
}

TEST_CASE("Vulkan analytic sky ambient follows radiance in deferred and forward", "[gpu][capture][calibration]")
{
    for (const bool forward : {false, true})
    {
        capture_fixture fixture;
        area_receiver(fixture);
        fixture.world.area_lights.clear();
        auto& environment = fixture.world.environment;
        environment.source = sky_source_mode::physical_atmosphere;
        environment.atmosphere.tint = {1.0f, 1.0f, 1.0f};
        environment.celestial.sun_direction = {0.0f, -1.0f, 0.0f};
        environment.lighting.source = environment_lighting_source_mode::follow_sky;
        environment.lighting.diffuse_intensity = 1.0f;
        fixture.world.items[0].material = fixture.service.create_material(area_material(1.0f, 0.0f, forward));
        const auto day = fixture.capture(0.0f, true);
        const auto radiance = hdr_pixel(day, 2080)[0];
        CHECK(radiance > 100.0f);
        environment.radiance_intensity = 2.0f;
        CHECK(hdr_pixel(fixture.capture(0.0f, true), 2080)[0] == Catch::Approx(radiance * 2.0f).epsilon(0.02f));
        environment.radiance_intensity = 1.0f;
        environment.celestial.sun_direction = {0.0f, 1.0f, 0.0f};
        CHECK(hdr_pixel(fixture.capture(0.0f, true), 2080)[0] == Catch::Approx(radiance * 0.025f).epsilon(0.02f));
    }
}

TEST_CASE("Vulkan textured material descriptors remain valid across repeated mesh draws", "[gpu][capture][materials]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    const auto graph = tools::compile_material_graph_json(R"({"version":1,"nodes":[
        {"id":"texture","type":"textureSample2D","values":{}},
        {"id":"out","type":"output","values":{}}],"connections":[
        {"from":{"nodeId":"texture","pin":"rgb"},"to":{"nodeId":"out","pin":"baseColor"}}]})");
    REQUIRE(graph);
    const auto evaluator = tools::make_graph_material_evaluator(graph.value());
    REQUIRE(evaluator);
    const auto generated = tools::generate_material_pass_slang(evaluator.value(), {}, material_pass::gbuffer);
    REQUIRE(generated);
    tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is required for textured material coverage");
    const auto compiled = compiler.compile({.source_path = "shared-texture-material.generated.slang",
                                            .source_override = generated.value().source,
                                            .entry_point = generated.value().entry_point,
                                            .profile = "spirv_1_5",
                                            .domain = shader_domain::surface,
                                            .stage = shader_stage::fragment,
                                            .target = shader_target::spirv,
                                            .required_passes = {material_pass::gbuffer}});
    REQUIRE(compiled);
    auto program = std::make_shared<material_runtime_program>();
    for (const auto& binding : graph.value().descriptor.textures)
        program->texture_bindings.push_back({.slot = binding.slot,
                                             .parameter_id = binding.parameter_id,
                                             .type = binding.type,
                                             .dimension_slot = binding.dimension_slot,
                                             .semantic = binding.semantic});
    program->passes.push_back({material_pass::gbuffer, generated.value().permutation, compiled.value()});
    texture_data texture;
    texture.width = texture.height = 1;
    texture.pixels = {std::byte{220}, std::byte{100}, std::byte{40}, std::byte{255}};
    material_descriptor material;
    material.runtime_program = std::move(program);
    material.shader_package = {1, 2};
    cooked_material_texture_manifest manifest;
    manifest.material = material.shader_package;
    REQUIRE(material.runtime_program->texture_bindings.size() == 1);
    manifest.textures.push_back({.binding = material.runtime_program->texture_bindings[0], .asset = {3, 4}});
    const std::array residents{
        std::pair{arc::assets::asset_guid{3, 4}, fixture.service.create_texture(std::move(texture))}};
    auto bound = bind_cooked_material_textures(std::move(material), manifest, residents);
    REQUIRE(bound);
    material = std::move(bound).value();
    fixture.world.items[0].material = fixture.service.create_material(material);
    auto second = fixture.world.items[0];
    second.object_id = make_render_object_id(42, 1);
    second.model(0, 3) = 0.45f;
    fixture.world.items[0].model(0, 3) = -0.45f;
    fixture.world.items.push_back(second);
    // Reuse both the material and each frame slot; descriptor writes after an
    // earlier draw would invalidate the command buffer, even with identical data.
    for (unsigned frame = 0; frame < 5; ++frame)
        fixture.render(1.0f / 60.0f);
    const auto captured =
        fixture.capture(0.0f, false, {render_capture_channel::object_id, render_capture_channel::base_color});
    const auto pixels = object_pixels(captured);
    const auto color = hdr_pixel(captured, pixels[pixels.size() / 2], render_capture_channel::base_color);
    CHECK(color[0] > color[1] + 0.1f);
    CHECK(color[1] > color[2] + 0.1f);
    CHECK(fixture.service.backend()->last_frame_profile().compiled_gbuffer_draws == 2);
}

TEST_CASE("Vulkan material instances share pipelines through updates and retirement", "[gpu][capture][materials]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    auto material = compiled_material();
    SECTION("G-buffer") {}
    SECTION("Forward")
    {
        material = area_material(0.5f, 0.0f, true);
    }
    fixture.world.items.resize(1);
    const auto prototype = fixture.world.items.front();
    fixture.world.items.clear();
    std::vector<material_handle> instances;
    for (unsigned index = 0; index < 24; ++index)
    {
        auto item = prototype;
        material.runtime_program = std::make_shared<material_runtime_program>(*material.runtime_program);
        item.material = fixture.service.create_material(material);
        item.object_id = make_render_object_id(41, 1);
        instances.push_back(item.material);
        fixture.world.items.push_back(item);
    }
    fixture.render(1.0f / 60.0f);
    auto profile = fixture.service.backend()->last_frame_profile();
    CHECK(profile.compiled_material_pipeline_creations == 1);
    CHECK(profile.compiled_material_pipeline_cache_hits == 23);
    CHECK(profile.cpu.compiled_pipeline_creation_ms > 0.0);
    const auto before = fixture.capture(0, true);
    // The first material created the pipeline; retiring it must not invalidate
    // the remaining instances' pipeline or compatible descriptor-set layouts.
    REQUIRE(fixture.service.destroy_material(instances.front()));
    fixture.world.items.erase(fixture.world.items.begin());
    for (unsigned frame = 0; frame < 5; ++frame)
        fixture.render(1.0f / 60.0f);
    auto changed = material;
    auto program = std::make_shared<material_runtime_program>(*material.runtime_program);
    ++program->generation;
    changed.runtime_program = std::move(program);
    REQUIRE(fixture.service.update_material(instances.back(), changed));
    fixture.render(1.0f / 60.0f);
    profile = fixture.service.backend()->last_frame_profile();
    CHECK(profile.compiled_material_pipeline_creations == 1);
    CHECK(profile.compiled_gbuffer_draws + profile.compiled_forward_draws == 23);
    const auto captured = fixture.capture(0, true);
    CHECK(channel(captured, render_capture_channel::scene_color).data ==
          channel(before, render_capture_channel::scene_color).data);
}

TEST_CASE("Vulkan compiled room remains visible after moving the camera inside", "[gpu][capture][materials]")
{
    bool gpu_driven = false;
    SECTION("CPU submission") {}
    SECTION("GPU submission")
    {
        gpu_driven = true;
    }
    capture_fixture fixture(gpu_driven);
    fixture.world.items[0].mesh = fixture.service.create_mesh(make_cube_mesh(10.0f));
    fixture.world.items[0].material = fixture.service.create_material(compiled_material());
    fixture.world.items[0].world_bounds = {{-5, -5, -5}, {5, 5, 5}};
    auto& camera = fixture.world.camera;
    camera.near_plane = 0.1f;
    camera.far_plane = 100.0f;
    camera.projection = {};
    camera.projection(0, 0) = camera.projection(1, 1) = 1.5f;
    camera.projection(2, 2) = 100.0f / (0.1f - 100.0f);
    camera.projection(2, 3) = 10.0f / (0.1f - 100.0f);
    camera.projection(3, 2) = -1;
    for (const float z : {8.0f, 0.0f})
    {
        camera.position = {0, 0, z};
        camera.view = arc::math::identity<float, 4>();
        camera.view(2, 3) = -z;
        camera.view_projection = arc::math::matmul(camera.projection, camera.view);
        REQUIRE(arc::math::try_inverse(camera.view_projection, camera.inverse_view_projection));
        camera.unjittered_inverse_view_projection = camera.inverse_view_projection;
        camera.camera_cut = true;
        for (unsigned frame = 0; frame < 12; ++frame)
        {
            fixture.render(1.0f / 60.0f);
            camera.camera_cut = false;
        }
        const auto captured =
            fixture.capture(0, false, {render_capture_channel::object_id, render_capture_channel::base_color});
        const auto pixels = object_pixels(captured);
        CHECK(pixels.size() > fixture.extent * fixture.extent / 2);
    }
}

TEST_CASE("Vulkan opaque G-buffer depth matches sloped geometry without shadow bias", "[gpu][capture][depth]")
{
    for (const unsigned path : {0u, 1u, 2u})
    {
        INFO("material path " << path);
        capture_fixture fixture(path != 0u, anti_aliasing_method::disabled);
        mesh_data mesh;
        mesh.vertices.resize(4);
        const float xy[4][2]{{-0.8f, -0.8f}, {0.8f, -0.8f}, {0.8f, 0.8f}, {-0.8f, 0.8f}};
        for (std::size_t i = 0; i < 4; ++i)
        {
            mesh.vertices[i].position[0] = xy[i][0];
            mesh.vertices[i].position[1] = xy[i][1];
            mesh.vertices[i].position[2] = 0.4f + 0.2f * xy[i][0];
            mesh.vertices[i].normal[2] = 1;
        }
        mesh.indices = {0, 1, 2, 0, 2, 3};
        fixture.world.items[0].mesh = fixture.service.create_mesh(std::move(mesh));
        if (path == 2u) fixture.world.items[0].material = fixture.service.create_material(compiled_material());
        const auto captured =
            fixture.capture(0, false, {render_capture_channel::linear_depth, render_capture_channel::object_id});
        const auto& depth = channel(captured, render_capture_channel::linear_depth);
        for (const auto x : {16u, 32u, 48u})
        {
            float z;
            const auto pixel = 32u * fixture.extent + x;
            std::memcpy(&z, depth.data.data() + pixel * sizeof(z), sizeof(z));
            const float ndc_x = (static_cast<float>(x) + 0.5f) * 2.0f / fixture.extent - 1.0f;
            CHECK(z == Catch::Approx(0.4f + 0.2f * ndc_x).margin(0.00001f));
        }
    }
}

TEST_CASE("Vulkan compiled materials preserve camera direction and texture-space skinned motion", "[gpu][capture]")
{
    capture_fixture fixture(true);
    fixture.world.items[0].material = fixture.service.create_material(compiled_material(true));
    fixture.world.camera.position[2] = 3.0f;
    skin_palette_data palette;
    palette.current = {arc::math::identity<float, 4>()};
    palette.previous = palette.current;
    palette.current[0](1, 3) = 0.2f;
    fixture.world.items[0].skin_matrices = fixture.service.create_skin_palette(palette);
    fixture.world.items[0].skin_joint_count = 1;
    (void)fixture.capture();
    const auto captured = fixture.capture();
    const auto& motion = channel(captured, render_capture_channel::motion_vectors);
    const auto& normals = channel(captured, render_capture_channel::world_normal);
    for (const auto i : object_pixels(captured))
    {
        CHECK(half(motion.data.data() + i * 4 + 2) == Catch::Approx(-0.1f).margin(0.02f));
        CHECK(half(normals.data.data() + i * 8 + 4) > 0.9f);
    }
}
#endif

#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
TEST_CASE("Vulkan LTC area lights agree across deferred and compiled forward paths", "[gpu][capture][ltc]")
{
    capture_fixture deferred(false, anti_aliasing_method::disabled);
    capture_fixture forward(false, anti_aliasing_method::disabled);
    area_receiver(deferred);
    area_receiver(forward);
    for (const float roughness : {0.08f, 0.4f, 0.9f})
        for (const float metallic : {0.0f, 1.0f})
        {
            deferred.world.items[0].material =
                deferred.service.create_material(area_material(roughness, metallic, false));
            forward.world.items[0].material = forward.service.create_material(area_material(roughness, metallic, true));
            for (const auto shape : {area_light_shape::rectangle, area_light_shape::disk})
                for (unsigned specimen = 0; specimen < 7; ++specimen)
                {
                    CAPTURE(roughness, metallic, shape, specimen);
                    auto light = area_light_event{.position = {0.0f, 0.0f, 1.5f},
                                                  .direction = {0.0f, 0.0f, -1.0f},
                                                  .intensity = 1.0f,
                                                  .width = 1.0f,
                                                  .height = 0.25f,
                                                  .shape = shape,
                                                  .intensity_unit = light_intensity_unit::nit};
                    auto camera = arc::math::vector3f{0.0f, 0.0f, 3.0f};
                    if (specimen == 1) light.direction[2] = 1.0f; // One-sided back face.
                    if (specimen == 2)
                    {
                        light.direction[2] = 1.0f;
                        light.two_sided = true;
                    }
                    if (specimen == 3)
                    {
                        light.width *= 2.0f;
                        light.height *= 2.0f;
                        light.position[2] = 3.5f;
                    }
                    if (specimen == 4) camera = {3.0f, 0.0f, 0.51f}; // Grazing view.
                    if (specimen == 5)
                    {
                        light.position[2] = -0.5f;
                        light.two_sided = true;
                    } // Below receiver.
                    if (specimen == 6) // Emitter straddles the physical horizon.
                    {
                        light.position = {2.0f, 0.0f, 0.5f};
                        light.direction = {-1.0f, 0.0f, 0.0f};
                        light.tangent = {0.0f, 0.0f, 1.0f};
                    }
                    deferred.world.area_lights[0] = forward.world.area_lights[0] = light;
                    deferred.world.camera.position = forward.world.camera.position = camera;
                    const auto a = area_pixels(deferred, false);
                    const auto b = area_pixels(forward, true);
                    REQUIRE(a.size() == b.size());
                    float peak = 0.0f;
                    float maximum_error = 0.0f;
                    for (std::size_t pixel = 0; pixel < a.size(); ++pixel)
                    {
                        peak = std::max(peak, b[pixel]);
                        maximum_error = std::max(maximum_error, std::abs(a[pixel] - b[pixel]));
                    }
                    CAPTURE(peak, maximum_error);
                    // G-buffer normals and material channels are quantized, unlike forward.
                    CHECK(maximum_error < 0.004f + peak * 0.06f);
                    CHECK(peak <= 1.05f); // Unit emitter / non-emissive, energy-bounded receiver.
                    if (specimen == 1 || specimen == 5) CHECK(peak < 0.0001f);
                    // A smooth metal can have negligible energy when the grazing
                    // reflection misses the finite emitter.
                    else if (metallic == 0.0f || specimen < 4u)
                        CHECK(peak > 0.0005f);
                }
        }
}

TEST_CASE("Vulkan LTC forward descriptors survive opaque and transparent material creation", "[gpu][capture][ltc]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    area_receiver(fixture);
    fixture.world.items[0].model(0, 0) = 0.5f;
    fixture.world.items[0].model(0, 3) = -0.5f;
    fixture.world.items[0].material = fixture.service.create_material(area_material(0.3f, 0.0f, true));
    auto second = fixture.world.items[0];
    second.model(0, 3) = 0.5f;
    second.object_id = make_render_object_id(42, 1);
    second.transparent = true;
    second.material = fixture.service.create_material(area_material(0.7f, 1.0f, true, material_alpha_mode::blend));
    fixture.world.items.push_back(second);
    const auto first = area_pixels(fixture, true, 2u);
    // Move the camera to verify that reused per-frame resources still receive new uniforms.
    fixture.world.camera.position = {0.5f, 0.0f, 2.0f};
    const auto next = area_pixels(fixture, true, 2u);
    CHECK(first != next);
}

TEST_CASE("Vulkan LTC radiance agrees with numerical area integration", "[gpu][capture][ltc]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    area_receiver(fixture);
    for (const float roughness : {0.4f, 0.9f})
        for (const auto shape : {area_light_shape::rectangle, area_light_shape::disk})
        {
            CAPTURE(roughness, shape);
            fixture.world.items[0].material = fixture.service.create_material(area_material(roughness, 0.0f, true));
            fixture.world.area_lights[0].shape = shape;
            const auto pixels = area_pixels(fixture, true);
            // Independent midpoint quadrature of Lambert + GGX, never the LTC lookup.
            // Pixel (32,32) is at (+1/64,-1/64,0.5) under the identity projection.
            constexpr unsigned samples = 256;
            const float height = shape == area_light_shape::disk ? 1.0f : 0.25f;
            const auto view = arc::math::normalize(arc::math::vector3f{-1.0f / 64.0f, 1.0f / 64.0f, 2.5f});
            double expected = 0.0;
            for (unsigned y = 0; y < samples; ++y)
                for (unsigned x = 0; x < samples; ++x)
                {
                    const float sx = (static_cast<float>(x) + 0.5f) / samples - 0.5f;
                    const float sy = ((static_cast<float>(y) + 0.5f) / samples - 0.5f) * height;
                    if (shape == area_light_shape::disk && sx * sx + sy * sy > 0.25f) continue;
                    const arc::math::vector3f to_light{sx - 1.0f / 64.0f, sy + 1.0f / 64.0f, 1.0f};
                    const auto direction = arc::math::normalize(to_light);
                    const auto half_direction = arc::math::normalize(direction + view);
                    const float distance_squared = arc::math::dot(to_light, to_light);
                    const float fresnel =
                        0.04f + 0.96f * std::pow(1.0f - arc::math::dot(direction, half_direction), 5.0f);
                    const float specular = ggx_distribution(half_direction[2], roughness) *
                                           smith_ggx_correlated(view[2], direction[2], roughness) * fresnel;
                    expected += (0.8f / arc::math::pi<float> + specular) * direction[2] * direction[2] /
                                distance_squared * height / (samples * samples);
                }
            CHECK(pixels[32u * 64u + 32u] == Catch::Approx(expected).epsilon(0.08).margin(0.0003));
        }
}

TEST_CASE("Vulkan LTC highlights follow emitter shape roughness size and distance", "[gpu][capture][ltc]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    area_receiver(fixture);
    fixture.world.items[0].material = fixture.service.create_material(area_material(0.04f, 1.0f, true));
    const auto horizontal = area_pixels(fixture, true);
    const auto moments = [](const std::vector<float>& pixels)
    {
        double x = 0.0, y = 0.0, total = 0.0;
        for (unsigned row = 0; row < 64; ++row)
            for (unsigned column = 0; column < 64; ++column)
            {
                const double value = pixels[row * 64 + column];
                x += value * (column - 31.5) * (column - 31.5);
                y += value * (row - 31.5) * (row - 31.5);
                total += value;
            }
        return std::array{x, y, total};
    };
    const auto h = moments(horizontal);
    REQUIRE(h[0] > h[1] * 3.0);
    fixture.world.area_lights[0].tangent = {0.0f, 1.0f, 0.0f};
    const auto vertical = area_pixels(fixture, true);
    const auto v = moments(vertical);
    CHECK(v[1] > v[0] * 3.0);
    CHECK(v[2] == Catch::Approx(h[2]).epsilon(0.02));
    fixture.world.area_lights[0].shape = area_light_shape::disk;
    const auto disk = moments(area_pixels(fixture, true));
    CHECK(disk[0] == Catch::Approx(disk[1]).epsilon(0.02));
    fixture.world.area_lights[0].shape = area_light_shape::rectangle;
    fixture.world.area_lights[0].tangent = {1.0f, 0.0f, 0.0f};
    fixture.world.items[0].material = fixture.service.create_material(area_material(0.8f, 1.0f, true));
    const auto rough = area_pixels(fixture, true);
    const auto r = moments(rough);
    CHECK(r[1] / r[2] > 2.0 * h[1] / h[2]);
    CHECK(*std::max_element(rough.begin(), rough.end()) <
          *std::max_element(horizontal.begin(), horizontal.end()) * 0.5f);
    fixture.world.area_lights[0].width *= 2.0f;
    fixture.world.area_lights[0].height *= 2.0f;
    const auto large = moments(area_pixels(fixture, true));
    CHECK(large[2] > r[2] * 1.5);
    fixture.world.area_lights[0].position[2] += 2.0f;
    const auto distant = moments(area_pixels(fixture, true));
    CHECK(distant[2] < large[2] * 0.5);
}
#endif

TEST_CASE("Vulkan exposure adapts equally over equal presentation time at 30 60 and 120 FPS", "[gpu][capture]")
{
    std::vector<float> values;
    for (const unsigned fps : {30u, 60u, 120u})
    {
        capture_fixture fixture(false, anti_aliasing_method::disabled);
        fixture.world.items.clear();
        fixture.world.environment.enabled = fixture.world.environment.sky_visible = true;
        fixture.world.environment.source = sky_source_mode::solid_color;
        fixture.world.environment.solid_color = {0.125f, 0.125f, 0.125f};
        fixture.world.camera.exposure.mode = exposure_mode::automatic;
        const auto initial = fixture.capture(0.0f, true);
        CHECK(initial.exposure_ev100 == Catch::Approx(0.0f).margin(0.055f));
        fixture.world.environment.solid_color = {2.0f, 2.0f, 2.0f};
        for (unsigned frame = 0; frame < fps; ++frame)
            fixture.render(1.0f / fps);
        const auto result = fixture.capture(0.0f, true);
        values.push_back(result.exposure_ev100);
        CHECK(result.exposure_ev100 > 0.0f);
        CHECK(result.exposure_ev100 < 4.0f);
    }
    CHECK(values[0] == Catch::Approx(values[1]).margin(0.001f));
    CHECK(values[1] == Catch::Approx(values[2]).margin(0.001f));
}

TEST_CASE("Vulkan rejected submissions never strand reset fences", "[gpu][capture]")
{
    for (const auto error : {VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_DEVICE_LOST})
    {
        capture_fixture fixture;
        (void)fixture.capture();
        fixture.fault_operation = vulkan::vulkan_frame_operation::submit;
        fixture.fault_result = error;
        fixture.fault_armed = true;
        fixture.submit(0.0f);
        const auto result = fixture.service.backend()->present_surface_frame(64, 64);
        REQUIRE_FALSE(result);
        REQUIRE_FALSE(fixture.fault_armed);
        const auto retry = fixture.service.backend()->present_surface_frame(64, 64);
        REQUIRE_FALSE(retry);
        CHECK(fixture.service.backend()->last_frame_profile().validation_error_count == 0);
        // Fixture teardown waits/retirement must terminate without a submission
        // ever signaling the fence. CTest's timeout also covers this destructor.
    }
}

TEST_CASE("Vulkan acquire and present failures recover through swapchain replacement", "[gpu][capture]")
{
    for (const auto operation : {vulkan::vulkan_frame_operation::acquire, vulkan::vulkan_frame_operation::present})
    {
        capture_fixture fixture;
        (void)fixture.capture();
        fixture.fault_operation = operation;
        fixture.fault_result = VK_ERROR_OUT_OF_DATE_KHR;
        fixture.fault_armed = true;
        fixture.submit(0.0f);
        (void)fixture.service.backend()->present_surface_frame(64, 64);
        REQUIRE_FALSE(fixture.fault_armed);
        CHECK(fixture.capture().succeeded);
    }
}

#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
TEST_CASE("Vulkan cookies match deferred and compiled forward and survive replacement", "[gpu][capture][shaping]")
{
    capture_fixture deferred(false, anti_aliasing_method::disabled);
    capture_fixture forward(false, anti_aliasing_method::disabled);
    area_receiver(deferred);
    area_receiver(forward);
    deferred.world.area_lights.clear();
    forward.world.area_lights.clear();
    deferred.world.items[0].material = deferred.service.create_material(area_material(0.6f, 0.0f, false));
    forward.world.items[0].material = forward.service.create_material(area_material(0.6f, 0.0f, true));
    const auto mask = [](int mode)
    {
        texture_data texture;
        texture.width = texture.height = 32;
        texture.color_space = texture_color_space::linear;
        texture.pixels.resize(32 * 32 * 4);
        for (unsigned y = 0; y < 32; ++y)
            for (unsigned x = 0; x < 32; ++x)
            {
                const auto value = static_cast<std::byte>(mode == 0 ? 0 : mode == 1 ? 255 : x < 16 ? 255 : 0);
                for (unsigned c = 0; c < 3; ++c)
                    texture.pixels[(y * 32 + x) * 4 + c] = value;
                texture.pixels[(y * 32 + x) * 4 + 3] = std::byte{255};
            }
        return texture;
    };
    const auto a_cookie = deferred.service.create_texture(mask(1));
    const auto b_cookie = forward.service.create_texture(mask(1));
    const auto parity = [&]()
    {
        auto a = area_pixels(deferred, false);
        const auto b = area_pixels(forward, true);
        float peak = 0, error = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            peak = std::max(peak, a[i]);
            error = std::max(error, std::abs(a[i] - b[i]));
        }
        CAPTURE(peak, error);
        REQUIRE(error < 0.004f + peak * 0.035f);
        return a;
    };
    for (const bool spot : {false, true})
    {
        CAPTURE(spot);
        const auto setup = [&](capture_fixture& fixture)
        {
            fixture.world.directional_lights.clear();
            fixture.world.spot_lights.clear();
            if (spot)
                fixture.world.spot_lights = {{.position = {0, 0, 1.5f},
                                              .direction = {0, 0, -1},
                                              .intensity = 1,
                                              .range = 10,
                                              .inner_angle = 0.8f,
                                              .outer_angle = 1.0f,
                                              .intensity_unit = light_intensity_unit::candela}};
            else
                fixture.world.directional_lights = {{.direction = {0, 0, -1}, .intensity = 1, .cookie_size = 2}};
        };
        setup(deferred);
        setup(forward);
        const auto baseline = parity();
        REQUIRE(*std::max_element(baseline.begin(), baseline.end()) > 0.05f);
        if (spot)
        {
            deferred.world.spot_lights[0].cookie_texture = a_cookie;
            forward.world.spot_lights[0].cookie_texture = b_cookie;
        }
        else
        {
            deferred.world.directional_lights[0].cookie_texture = a_cookie;
            forward.world.directional_lights[0].cookie_texture = b_cookie;
        }
        REQUIRE(deferred.service.update_texture(a_cookie, mask(1)));
        REQUIRE(forward.service.update_texture(b_cookie, mask(1)));
        const auto white = parity();
        for (std::size_t i = 0; i < white.size(); ++i)
            CHECK(white[i] == Catch::Approx(baseline[i]).margin(0.002f));
        REQUIRE(deferred.service.backend()->last_frame_profile().light_shaping.cookies == 1u);
        REQUIRE(deferred.service.update_texture(a_cookie, mask(0)));
        REQUIRE(forward.service.update_texture(b_cookie, mask(0)));
        const auto black = parity();
        CHECK(*std::max_element(black.begin(), black.end()) < 0.0001f);
        REQUIRE(deferred.service.update_texture(a_cookie, mask(2)));
        REQUIRE(forward.service.update_texture(b_cookie, mask(2)));
        const auto split = parity();
        const std::size_t left = 32 * 64 + 20;
        const std::size_t right = 32 * 64 + 44;
        CHECK(split[left] > baseline[left] * 0.9f);
        CHECK(split[right] < baseline[right] * 0.1f);
        if (spot)
            deferred.world.spot_lights[0].tangent = forward.world.spot_lights[0].tangent = {-1, 0, 0};
        else
            deferred.world.directional_lights[0].tangent = forward.world.directional_lights[0].tangent = {-1, 0, 0};
        const auto rotated = parity();
        CHECK(rotated[left] < baseline[left] * 0.1f);
        CHECK(rotated[right] > baseline[right] * 0.9f);
    }
    REQUIRE(deferred.service.destroy_texture(a_cookie));
    REQUIRE(forward.service.destroy_texture(b_cookie));
    const auto missing = parity();
    CHECK(*std::max_element(missing.begin(), missing.end()) > 0.05f);
    const auto& profile = deferred.service.backend()->last_frame_profile().light_shaping;
    CHECK(profile.cookies == 0u);
    CHECK(profile.diagnostics.size() == 1u);
    // A new resource may reuse an index, but must never satisfy an old generation.
    (void)deferred.service.create_texture(mask(0));
    (void)forward.service.create_texture(mask(0));
    const auto reused = parity();
    for (std::size_t i = 0; i < reused.size(); ++i)
        CHECK(reused[i] == Catch::Approx(missing[i]).margin(0.002f));
}

TEST_CASE("Vulkan Type C IES orientation and modulation match both lighting paths", "[gpu][capture][shaping]")
{
    for (const auto quality : {render_quality_tier::low, render_quality_tier::medium})
        for (const bool compiled : {false, true})
        {
            CAPTURE(compiled, quality);
            capture_fixture fixture(false, anti_aliasing_method::disabled, quality);
            area_receiver(fixture);
            fixture.world.area_lights.clear();
            fixture.world.items[0].material = fixture.service.create_material(area_material(0.6f, 0, compiled));
            fixture.world.point_lights = {
                {.position = {0, 0, 1.5f}, .intensity = 1, .intensity_unit = light_intensity_unit::candela}};
            const auto baseline = area_pixels(fixture, compiled);
            photometric_profile profile{.vertical_angles_degrees = {0, 90, 180},
                                        .horizontal_angles_degrees = {0},
                                        .normalized_candela = {0.25f, 0.5f, 1.0f}};
            auto texture = make_photometric_texture(profile);
            REQUIRE(texture);
            const auto handle = fixture.service.create_texture(std::move(texture).value());
            fixture.world.point_lights[0].ies_texture = handle;
            const auto shaped = area_pixels(fixture, compiled);
            constexpr auto center = 32 * 64 + 32;
            REQUIRE(baseline[center] > 0.05f);
            CHECK(shaped[center] / baseline[center] == Catch::Approx(0.25f).margin(0.015f));
            CHECK(fixture.service.backend()->last_frame_profile().light_shaping.ies_profiles == 1u);
            fixture.world.point_lights[0].direction = {0, 0, 1};
            const auto rotated = area_pixels(fixture, compiled);
            CHECK(rotated[center] / baseline[center] == Catch::Approx(1.0f).margin(0.02f));
            fixture.world.point_lights[0].ies_texture = {};
            fixture.world.point_lights[0].cookie_texture = handle;
            const auto unsupported = area_pixels(fixture, compiled);
            CHECK(unsupported[center] == Catch::Approx(baseline[center]).margin(0.002f));
            CHECK(fixture.service.backend()->last_frame_profile().light_shaping.diagnostics.size() == 1u);
            fixture.world.point_lights.clear();
            fixture.world.spot_lights = {{.position = {0, 0, 1.5f},
                                          .direction = {0, 0, -1},
                                          .intensity = 1,
                                          .inner_angle = 0.8f,
                                          .outer_angle = 1.0f,
                                          .intensity_unit = light_intensity_unit::candela}};
            const auto spot_baseline = area_pixels(fixture, compiled);
            fixture.world.spot_lights[0].ies_texture = handle;
            const auto spot_shaped = area_pixels(fixture, compiled);
            CHECK(spot_shaped[center] / spot_baseline[center] == Catch::Approx(0.25f).margin(0.015f));
            texture_data colored;
            colored.width = colored.height = 1;
            colored.pixels = {std::byte{128}, std::byte{64}, std::byte{0}, std::byte{255}};
            fixture.world.spot_lights[0].cookie_texture = fixture.service.create_texture(std::move(colored));
            const auto combined = fixture.capture(0.0f, true);
            const auto rgb = hdr_pixel(combined, center);
            // The cookie is sRGB, while IES and accumulated light are linear.
            CHECK(rgb[0] / spot_shaped[center] == Catch::Approx(0.21586f).margin(0.004f));
            CHECK(rgb[1] / spot_shaped[center] == Catch::Approx(0.05127f).margin(0.003f));
            CHECK(rgb[2] == 0.0f);
            CHECK(combined.profile.light_shaping.cookies == 1u);
            CHECK(combined.profile.light_shaping.ies_profiles == 1u);
            CHECK(combined.profile.light_shaping.resident_layers == 2u);
        }
}
namespace
{
render_frame_capture_result calibration_capture(capture_fixture& fixture, bool emissive_channel = false)
{
    std::vector channels{render_capture_channel::scene_color, render_capture_channel::output_color};
    if (emissive_channel) channels.push_back(render_capture_channel::emissive);
    return fixture.capture(0.0f, false, std::move(channels));
}

float luminance(arc::math::vector3f rgb)
{
    return rgb[0] * 0.2126f + rgb[1] * 0.7152f + rgb[2] * 0.0722f;
}

// Independent scalar reference for the neutral axis of ARC's fitted ACES + sRGB output.
float neutral_output(float exposed)
{
    const float aces = std::clamp((exposed * (exposed + 0.0245786f) - 0.000090537f) /
                                      (exposed * (0.983729f * exposed + 0.432951f) + 0.238081f),
                                  0.0f, 1.0f);
    return aces <= 0.0031308f ? aces * 12.92f : 1.055f * std::pow(aces, 1.0f / 2.4f) - 0.055f;
}

void check_neutral_output(const render_frame_capture_result& capture, std::size_t pixel, float radiance)
{
    const auto& output = channel(capture, render_capture_channel::output_color);
    REQUIRE(
        (output.format == render_capture_format::rgba8_unorm || output.format == render_capture_format::bgra8_unorm));
    const float expected = neutral_output(radiance * capture.exposure_multiplier);
    for (unsigned component = 0; component < 3; ++component)
        CHECK(std::to_integer<unsigned>(output.data[pixel * 4 + component]) / 255.0f ==
              Catch::Approx(expected).margin(2.0f / 255.0f));
}

void report_calibration(const char* name, const render_frame_capture_result& capture)
{
    const auto& hdr = channel(capture, render_capture_channel::scene_color);
    double mean = 0.0;
    float peak = 0.0f;
    for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(hdr.width) * hdr.height; ++pixel)
    {
        const float value = luminance(hdr_pixel(capture, pixel));
        REQUIRE(value >= 0.0f);
        mean += value;
        peak = std::max(peak, value);
    }
    mean /= hdr.width * hdr.height;
    const auto center = hdr_pixel(capture, (hdr.height / 2) * hdr.width + hdr.width / 2);
    const auto& output = channel(capture, render_capture_channel::output_color);
    const auto center_offset = ((output.height / 2) * output.width + output.width / 2) * 4;
    const bool bgra = output.format == render_capture_format::bgra8_unorm;
    std::cout << "CALIBRATION," << name << ",meanNit=" << mean << ",peakNit=" << peak
              << ",centerNit=" << luminance(center) << ",EV100=" << capture.exposure_ev100
              << ",meterEV100=" << capture.metered_ev100 << ",multiplier=" << capture.exposure_multiplier
              << ",centerSDR_RGB=" << std::to_integer<unsigned>(output.data[center_offset + (bgra ? 2 : 0)]) << ':'
              << std::to_integer<unsigned>(output.data[center_offset + 1]) << ':'
              << std::to_integer<unsigned>(output.data[center_offset + (bgra ? 0 : 2)])
              << ",quality=" << static_cast<unsigned>(capture.profile.configuration.quality)
              << ",compiledForward=" << capture.profile.compiled_forward_draws
              << ",shader=" << capture.builtin_shader_bundle << '\n';
}

texture_data constant_hdr(float value)
{
    texture_data texture;
    texture.width = 8;
    texture.height = 4;
    texture.format = texture_format::rgba32f;
    texture.color_space = texture_color_space::linear;
    texture.pixels.resize(8 * 4 * 4 * sizeof(float));
    const std::array rgba{value, value, value, 1.0f};
    for (unsigned pixel = 0; pixel < 8 * 4; ++pixel)
        std::memcpy(texture.pixels.data() + pixel * sizeof(rgba), rgba.data(), sizeof(rgba));
    return texture;
}

void constant_background(capture_fixture& fixture, float value)
{
    fixture.world.items.clear();
    auto& environment = fixture.world.environment;
    environment.enabled = environment.sky_visible = true;
    environment.source = sky_source_mode::solid_color;
    environment.solid_color = {value, value, value};
}
} // namespace

TEST_CASE("Vulkan HDR backgrounds meter in nits and apply exposure and output exactly once",
          "[gpu][capture][calibration]")
{
    for (const auto quality : {render_quality_tier::low, render_quality_tier::medium})
    {
        capture_fixture fixture(false, anti_aliasing_method::disabled, quality);
        constant_background(fixture, 1.0f);
        fixture.world.camera.exposure.mode = exposure_mode::automatic;
        fixture.world.camera.exposure.maximum_ev100 = 40.0f;
        fixture.world.camera.exposure.minimum_ev100 = -20.0f;
        REQUIRE(fixture.service.backend()->capabilities().full_range_hdr);
        // Defaults intentionally leave celestial bodies enabled; they must not contaminate authored backgrounds.
        fixture.world.environment.clouds.enabled = true;
        fixture.world.environment.clouds.cumulus = {.enabled = true, .coverage = 1.0f, .density = 1.0f};
        fixture.world.environment.atmosphere.exposure = 7.0f;
        for (const bool hdri : {false, true})
            for (const float value :
                 {0.000001f, 0.001f, 0.125f, 1.0f, 100.0f, 1000.0f, 60000.0f, 1000000.0f, 1000000000.0f})
            {
                CAPTURE(hdri, value, quality);
                auto& environment = fixture.world.environment;
                environment.source = hdri ? sky_source_mode::hdri : sky_source_mode::solid_color;
                environment.solid_color = {value, value, value};
                if (hdri) environment.hdri_texture = fixture.service.create_texture(constant_hdr(value));
                ++fixture.world.world_epoch;
                const auto captured = calibration_capture(fixture);
                const auto expected_ev = std::log2(value * 8.0f);
                CHECK(captured.exposure_ev100 == Catch::Approx(expected_ev).margin(0.056f));
                CHECK(captured.metered_ev100 == Catch::Approx(expected_ev).margin(0.056f));
                CHECK(captured.metered_sample_weight == 256u);
                CHECK(captured.exposure_settings_used.mode == exposure_mode::automatic);
                CHECK(captured.exposure_multiplier == Catch::Approx(std::exp2(-captured.exposure_ev100) / 1.2f));
                for (const std::size_t pixel : {0u, 32u * 64u + 32u, 4095u})
                {
                    const auto rgb = hdr_pixel(captured, pixel);
                    for (unsigned c = 0; c < 3; ++c)
                        CHECK(rgb[c] == Catch::Approx(value).epsilon(0.001f));
                    check_neutral_output(captured, pixel, value);
                }
                report_calibration(hdri ? "hdri" : "constant", captured);
                if (hdri) fixture.service.destroy_texture(environment.hdri_texture);
            }
    }
}

TEST_CASE("Vulkan manual exposure reports the immediately applied bounded EV and compensation",
          "[gpu][capture][calibration]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    constant_background(fixture, 100.0f);
    auto initial = calibration_capture(fixture);
    CHECK(initial.exposure_ev100 == 0.0f);
    fixture.world.camera.exposure.manual_ev100 = 10.0f;
    fixture.world.camera.exposure.compensation_ev = 1.0f;
    const auto changed = calibration_capture(fixture);
    REQUIRE(changed.exposure_ev100 == 10.0f);
    CHECK(changed.exposure_settings_used.compensation_ev == 1.0f);
    check_neutral_output(changed, 2080, 100.0f);
    fixture.world.camera.exposure.manual_ev100 = 30.0f;
    fixture.world.camera.exposure.maximum_ev100 = 12.0f;
    const auto bounded = calibration_capture(fixture);
    REQUIRE(bounded.exposure_ev100 == 12.0f);
    check_neutral_output(bounded, 2080, 100.0f);
    CHECK(hdr_pixel(bounded, 2080)[0] == hdr_pixel(initial, 2080)[0]);
}

TEST_CASE("Vulkan center weighted metering favors the subject in mixed lighting", "[gpu][capture][calibration]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    area_receiver(fixture);
    fixture.world.area_lights.clear();
    fixture.world.environment.sky_visible = true;
    fixture.world.environment.source = sky_source_mode::solid_color;
    fixture.world.environment.solid_color = {1000.0f, 1000.0f, 1000.0f};
    fixture.world.items[0].model(0, 0) = fixture.world.items[0].model(1, 1) = 0.5f;
    material_descriptor emitter;
    emitter.base_color = {0.0f, 0.0f, 0.0f, 1.0f};
    emitter.emissive_factor = {1.0f, 1.0f, 1.0f};
    fixture.world.items[0].material = fixture.service.create_material(emitter);
    fixture.world.camera.exposure.mode = exposure_mode::automatic;
    const auto average = calibration_capture(fixture);
    fixture.world.camera.exposure.metering = exposure_metering_mode::center_weighted;
    ++fixture.world.world_epoch;
    const auto centered = calibration_capture(fixture);
    CHECK(average.metered_sample_weight == 256u);
    CHECK(centered.metered_sample_weight > average.metered_sample_weight);
    CHECK(centered.exposure_ev100 < average.exposure_ev100 - 1.0f);
    CHECK(centered.exposure_settings_used.metering == exposure_metering_mode::center_weighted);
    CHECK(hdr_pixel(centered, 2080)[0] == Catch::Approx(1.0f));
    report_calibration("mixed-average", average);
    report_calibration("mixed-center", centered);
    // Composition changes adapt rather than snapping once the history is valid.
    fixture.world.environment.solid_color = {1.0f, 1.0f, 1.0f};
    fixture.render(0.1f);
    const auto adapting = calibration_capture(fixture);
    CHECK(adapting.exposure_ev100 < centered.exposure_ev100);
    CHECK(adapting.exposure_ev100 > 3.0f);
    ++fixture.world.world_epoch;
    CHECK(calibration_capture(fixture).exposure_ev100 == Catch::Approx(3.0f).margin(0.056f));
}

TEST_CASE("Vulkan emission and neutral lux receivers have quantitative deferred forward references",
          "[gpu][capture][calibration]")
{
    for (const bool forward : {false, true})
    {
        capture_fixture fixture(false, anti_aliasing_method::disabled);
        area_receiver(fixture);
        fixture.world.area_lights.clear();
        fixture.world.camera.exposure.manual_ev100 = 10.0f;
        for (const float strength : {1.0f, 100.0f, 1000.0f})
        {
            CAPTURE(forward, strength);
            material_descriptor emitter;
            emitter.base_color = {0.0f, 0.0f, 0.0f, 1.0f};
            emitter.emissive_factor = {1.0f, 1.0f, 1.0f};
            emitter.emissive_strength = strength;
            if (forward)
            {
                emitter.render_path = material_render_path::clustered_forward;
                emitter.deferred_compatible = false;
                emitter = compile_capture_material(emitter,
                                                   "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                                                   "ArcSurfaceData s = arcDefaultSurface(input.normalWS); "
                                                   "s.baseColor = float3(0.0); s.emissiveRadiance = float3(" +
                                                       std::to_string(strength) + "); return s; }",
                                                   material_pass::forward);
            }
            fixture.world.items[0].material = fixture.service.create_material(emitter);
            const auto captured = calibration_capture(fixture, !forward);
            REQUIRE(captured.profile.compiled_forward_draws == (forward ? 1u : 0u));
            CHECK(hdr_pixel(captured, 2080)[0] == Catch::Approx(strength).epsilon(0.001f));
            if (!forward)
                CHECK(hdr_pixel(captured, 2080, render_capture_channel::emissive)[0] ==
                      Catch::Approx(strength).epsilon(0.001f));
            check_neutral_output(captured, 2080, strength);
            report_calibration(forward ? "emission-forward" : "emission-deferred", captured);
        }
        auto receiver = area_material(1.0f, 0.0f, forward);
        receiver.base_color = {0.18f, 0.18f, 0.18f, 1.0f};
        if (forward)
            receiver = compile_capture_material(receiver,
                                                "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                                                "ArcSurfaceData s = arcDefaultSurface(input.normalWS); "
                                                "s.baseColor = float3(0.18); s.roughness = 1.0; return s; }",
                                                material_pass::forward);
        fixture.world.items[0].material = fixture.service.create_material(receiver);
        for (const float lux : {100.0f, 10000.0f})
        {
            fixture.world.directional_lights = {{.direction = {0.0f, 0.0f, -1.0f},
                                                 .intensity = lux,
                                                 .casts_shadows = false,
                                                 .intensity_unit = light_intensity_unit::lux}};
            const auto captured = calibration_capture(fixture);
            // Normal-incidence Lambert + GGX at alpha=1, including ARC's Fresnel/multiscatter energy split.
            const float multiscatter = 1.0f + 0.04f * (1.0f / 0.72f - 1.0f);
            const float expected = lux * (0.18f * 0.96f + 0.04f * 0.25f * multiscatter) / arc::math::pi<float>;
            CHECK(hdr_pixel(captured, 2080)[0] == Catch::Approx(expected).epsilon(0.02f));
            report_calibration(forward ? "lux-forward" : "lux-deferred", captured);
        }
    }
}

TEST_CASE("Vulkan day and night calibration audit records sky and follow sky receivers", "[gpu][capture][calibration]")
{
    capture_fixture fixture(false, anti_aliasing_method::disabled);
    fixture.world.items.clear();
    auto& environment = fixture.world.environment;
    environment.enabled = environment.sky_visible = true;
    environment.celestial.stars_enabled = environment.celestial.moon_enabled = false;
    fixture.world.camera.exposure.mode = exposure_mode::automatic;
    for (const bool night : {false, true})
    {
        environment.celestial.sun_direction =
            night ? arc::math::vector3f{0.0f, 1.0f, 0.0f} : arc::math::vector3f{0.0f, -1.0f, 0.0f};
        for (const bool horizon : {false, true})
        {
            fixture.world.camera.forward =
                horizon ? arc::math::vector3f{0.0f, 0.0f, -1.0f} : arc::math::vector3f{0.0f, 1.0f, 0.0f};
            fixture.world.camera.up =
                horizon ? arc::math::vector3f{0.0f, 1.0f, 0.0f} : arc::math::vector3f{0.0f, 0.0f, -1.0f};
            ++fixture.world.world_epoch;
            report_calibration(night ? (horizon ? "night-horizon" : "night-zenith")
                                     : (horizon ? "day-horizon" : "day-zenith"),
                               calibration_capture(fixture));
        }
    }
    // Resolve the small sun disk for a quantitative audit (not a claim of calibrated solar radiance).
    environment.celestial.sun_direction = {0.0f, -1.0f, 0.0f};
    fixture.world.camera.forward = {0.0f, 1.0f, 0.0f};
    fixture.world.camera.up = {0.0f, 0.0f, -1.0f};
    fixture.world.camera.projection(1, 1) = 1000.0f;
    ++fixture.world.world_epoch;
    report_calibration("sun-disk", calibration_capture(fixture));

    capture_fixture receiver(false, anti_aliasing_method::disabled);
    area_receiver(receiver);
    receiver.world.area_lights.clear();
    receiver.world.environment.lighting.source = environment_lighting_source_mode::follow_sky;
    receiver.world.environment.lighting.diffuse_intensity = 1.0f;
    receiver.world.environment.lighting.specular_intensity = 1.0f;
    material_descriptor neutral;
    neutral.base_color = {0.18f, 0.18f, 0.18f, 1.0f};
    neutral.roughness = 1.0f;
    receiver.world.items[0].material = receiver.service.create_material(neutral);
    receiver.world.camera.exposure.mode = exposure_mode::automatic;
    for (const bool night : {false, true})
    {
        receiver.world.environment.celestial.sun_direction = {0.0f, night ? 1.0f : -1.0f, 0.0f};
        ++receiver.world.world_epoch;
        report_calibration(night ? "night-follow-sky" : "day-follow-sky", calibration_capture(receiver));
    }
    // Quantify the original emissive visibility report with sky occupying most of the image.
    receiver.world.environment.sky_visible = true;
    receiver.world.items[0].model(0, 0) = receiver.world.items[0].model(1, 1) = 0.4f;
    for (const bool night : {false, true})
    {
        receiver.world.environment.celestial.sun_direction = {0.0f, night ? 1.0f : -1.0f, 0.0f};
        for (const float strength : {1.0f, 100.0f, 1000.0f})
        {
            neutral.emissive_factor = {0.0f, 0.0f, 1.0f};
            neutral.emissive_strength = strength;
            receiver.world.items[0].material = receiver.service.create_material(neutral);
            ++receiver.world.world_epoch;
            const auto captured = calibration_capture(receiver, true);
            CHECK(hdr_pixel(captured, 2080, render_capture_channel::emissive)[2] == Catch::Approx(strength));
            CHECK(hdr_pixel(captured, 2080)[2] >= strength);
            report_calibration(night ? "night-blue-emission" : "day-blue-emission", captured);
        }
    }
}

TEST_CASE("Vulkan full range radiance survives material paths and transparent blending",
          "[gpu][capture][calibration][hdr]")
{
    for (unsigned path = 0; path < 5; ++path)
    {
        const bool gpu = path == 4;
        const bool compiled = path == 1 || path == 2 || path == 3;
        const bool forward = path == 2 || path == 3;
        const bool transparent = path == 3;
        capture_fixture fixture(gpu, anti_aliasing_method::disabled);
        REQUIRE(fixture.service.backend()->capabilities().full_range_hdr);
        area_receiver(fixture);
        fixture.world.area_lights.clear();
        fixture.world.environment.sky_visible = true;
        fixture.world.environment.source = sky_source_mode::solid_color;
        fixture.world.environment.solid_color = {100000.0f, 100000.0f, 100000.0f};
        fixture.world.camera.exposure.manual_ev100 = 25.0f;
        fixture.world.camera.exposure.maximum_ev100 = 40.0f;
        for (const float value : {60000.0f, 1000000.0f, 1000000000.0f})
        {
            CAPTURE(path, value);
            material_descriptor emitter;
            emitter.base_color = {0.0f, 0.0f, 0.0f, transparent ? 0.25f : 1.0f};
            emitter.emissive_factor = {value, value, value};
            if (transparent) emitter.alpha_mode = material_alpha_mode::blend;
            if (forward)
            {
                emitter.render_path = material_render_path::clustered_forward;
                emitter.deferred_compatible = false;
            }
            if (compiled)
                emitter = compile_capture_material(
                    emitter,
                    "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { "
                    "ArcSurfaceData s = arcDefaultSurface(input.normalWS); s.baseColor = float3(0.0); "
                    "s.opacity = " +
                        std::string(transparent ? "0.25" : "1.0") + "; s.emissiveRadiance = float3(" +
                        std::to_string(value) + "); return s; }",
                    forward ? material_pass::forward : material_pass::gbuffer);
            fixture.world.items[0].transparent = transparent;
            fixture.world.items[0].material = fixture.service.create_material(emitter);
            const auto result = calibration_capture(fixture, !forward);
            REQUIRE(channel(result, render_capture_channel::scene_color).format == render_capture_format::rgba32_float);
            CHECK(result.profile.compiled_gbuffer_draws == (path == 1 ? 1u : 0u));
            CHECK(result.profile.compiled_forward_draws == (forward ? 1u : 0u));
            if (gpu)
            {
                REQUIRE(result.profile.gpu_scene.enabled);
                REQUIRE(result.profile.gpu_scene.binding_model == gpu_resource_binding_model::bindless);
                REQUIRE(result.profile.gpu_scene.fallback_reason.empty());
            }
            const float expected = transparent ? value * 0.25f + 100000.0f * 0.75f : value;
            const auto rgb = hdr_pixel(result, 2080);
            for (unsigned component = 0; component < 3; ++component)
                CHECK(rgb[component] == Catch::Approx(expected).epsilon(0.0001f));
            if (!forward)
                CHECK(hdr_pixel(result, 2080, render_capture_channel::emissive)[0] ==
                      Catch::Approx(value).epsilon(0.0001f));
            check_neutral_output(result, 2080, expected);
        }
    }
}

TEST_CASE("Vulkan temporal radiance and log moments remain finite across bright and dim resets",
          "[gpu][capture][calibration][hdr]")
{
    capture_fixture fixture;
    REQUIRE(fixture.service.backend()->capabilities().full_range_hdr);
    area_receiver(fixture);
    fixture.world.area_lights.clear();
    fixture.world.camera.exposure.minimum_ev100 = -20.0f;
    fixture.world.camera.exposure.maximum_ev100 = 40.0f;
    for (const float value : {1000000000.0f, 1000.0f, 0.001f})
    {
        CAPTURE(value);
        material_descriptor emitter;
        emitter.base_color = {0.0f, 0.0f, 0.0f, 1.0f};
        emitter.emissive_factor = {value, value, value};
        fixture.world.items[0].material = fixture.service.create_material(emitter);
        fixture.world.camera.exposure.manual_ev100 = std::log2(value * 8.0f);
        ++fixture.world.world_epoch;
        for (unsigned frame = 0; frame < 3; ++frame)
        {
            const auto result =
                fixture.capture(0.0f, false,
                                {render_capture_channel::scene_color, render_capture_channel::output_color,
                                 render_capture_channel::temporal_color, render_capture_channel::temporal_moments,
                                 render_capture_channel::temporal_confidence});
            CHECK(result.profile.temporal.history_valid == (frame != 0));
            const auto& moments = channel(result, render_capture_channel::temporal_moments);
            REQUIRE(moments.format == render_capture_format::rg16_float);
            const float log_luminance = std::log2(1.0f + value);
            CHECK(half(moments.data.data() + 2080 * 4) == Catch::Approx(log_luminance).epsilon(0.002f));
            CHECK(half(moments.data.data() + 2080 * 4 + 2) ==
                  Catch::Approx(log_luminance * log_luminance).epsilon(0.002f).margin(0.0000001f));
            for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(moments.width) * moments.height; ++pixel)
            {
                (void)half(moments.data.data() + pixel * 4);
                (void)half(moments.data.data() + pixel * 4 + 2);
                const auto rgb = hdr_pixel(result, pixel, render_capture_channel::temporal_color);
                CHECK(rgb[0] == Catch::Approx(value).epsilon(0.0001f));
            }
            check_neutral_output(result, 2080, value);
        }
    }
    // Exposure changes do not rescale raw temporal history, and the ACES curve
    // must saturate finite extreme highlights without inf/inf producing black.
    material_descriptor extreme;
    extreme.base_color = {0.0f, 0.0f, 0.0f, 1.0f};
    extreme.emissive_factor = {1.0e20f, 1.0e20f, 1.0e20f};
    fixture.world.items[0].material = fixture.service.create_material(extreme);
    fixture.world.camera.exposure.manual_ev100 = 0.0f;
    const auto result = fixture.capture(0.0f, false,
                                        {render_capture_channel::scene_color, render_capture_channel::output_color,
                                         render_capture_channel::temporal_color});
    CHECK(hdr_pixel(result, 2080, render_capture_channel::temporal_color)[0] == Catch::Approx(1.0e20f));
    const auto& output = channel(result, render_capture_channel::output_color);
    for (unsigned component = 0; component < 3; ++component)
        CHECK(std::to_integer<unsigned>(output.data[2080 * 4 + component]) >= 254u);
}

TEST_CASE("Vulkan half precision compatibility retains finite temporal moments and reports its range",
          "[gpu][capture][calibration][hdr]")
{
    capture_fixture fixture(false, anti_aliasing_method::taa, render_quality_tier::low, true);
    REQUIRE_FALSE(fixture.service.backend()->capabilities().full_range_hdr);
    REQUIRE_FALSE(fixture.service.resolved_config().features.full_range_hdr);
    REQUIRE(std::any_of(fixture.service.resolved_config().fallback_reasons.begin(),
                        fixture.service.resolved_config().fallback_reasons.end(),
                        [](const auto& reason) { return reason.find("65504") != std::string::npos; }));
    area_receiver(fixture);
    fixture.world.area_lights.clear();
    fixture.world.camera.exposure.manual_ev100 = 15.0f;
    material_descriptor emitter;
    emitter.base_color = {0.0f, 0.0f, 0.0f, 1.0f};
    emitter.emissive_factor = {60000.0f, 60000.0f, 60000.0f};
    fixture.world.items[0].material = fixture.service.create_material(emitter);
    for (unsigned frame = 0; frame < 2; ++frame)
    {
        const auto result =
            fixture.capture(0.0f, false,
                            {render_capture_channel::scene_color, render_capture_channel::output_color,
                             render_capture_channel::temporal_color, render_capture_channel::temporal_moments});
        CHECK(channel(result, render_capture_channel::scene_color).format == render_capture_format::rgba16_float);
        CHECK(channel(result, render_capture_channel::temporal_color).format == render_capture_format::rgba16_float);
        CHECK(hdr_pixel(result, 2080, render_capture_channel::temporal_color)[0] ==
              Catch::Approx(60000.0f).epsilon(0.001f));
        const auto& moments = channel(result, render_capture_channel::temporal_moments);
        CHECK(half(moments.data.data() + 2080 * 4 + 2) ==
              Catch::Approx(std::pow(std::log2(60001.0f), 2.0f)).epsilon(0.002f));
        check_neutral_output(result, 2080, 60000.0f);
    }
}

namespace
{
texture_data temporal_checker(float scale)
{
    texture_data texture;
    texture.width = 256;
    texture.height = 128;
    texture.format = texture_format::rgba32f;
    texture.color_space = texture_color_space::linear;
    texture.pixels.resize(texture.width * texture.height * 4 * sizeof(float));
    for (unsigned y = 0; y < texture.height; ++y)
        for (unsigned x = 0; x < texture.width; ++x)
        {
            const float value = ((x + y) % 2 ? 2.0f : 0.5f) * scale;
            const std::array rgba{value, value, value, 1.0f};
            std::memcpy(texture.pixels.data() + (y * texture.width + x) * sizeof(rgba), rgba.data(), sizeof(rgba));
        }
    return texture;
}
} // namespace

TEST_CASE("Vulkan temporal blending follows current exposure across radiance scales",
          "[gpu][capture][calibration][temporal-exposure]")
{
    // A uniform previous frame lies inside the new checkerboard's neighborhood
    // bounds. This measures actual history blending, not just finite storage.
    for (const bool half_precision : {false, true})
    {
        capture_fixture fixture(false, anti_aliasing_method::taa,
                                half_precision ? render_quality_tier::low : render_quality_tier::medium, half_precision,
                                {.sharpening = 0.0f});
        auto& exposure = fixture.world.camera.exposure;
        exposure.minimum_ev100 = -20;
        exposure.maximum_ev100 = 40;
        for (const float scale : {1.0f / 128.0f, 128.0f, 2097152.0f})
        {
            if (half_precision && scale > 65504.0f) continue;
            const auto checker = fixture.service.create_texture(temporal_checker(scale));
            for (unsigned mode = 0; mode < 5; ++mode)
            {
                CAPTURE(scale, mode, half_precision);
                constant_background(fixture, scale);
                exposure.mode = mode == 3 ? exposure_mode::automatic : exposure_mode::manual;
                exposure.manual_ev100 = std::log2(scale * 8.0f);
                exposure.compensation_ev = 0.0f;
                ++fixture.world.world_epoch;
                fixture.render(0.0f);
                // Exercise immediate manual EV and compensation edits, partial
                // highlight reactivity, and automatic exposure without a reset.
                if (mode == 1 || mode == 3) exposure.compensation_ev = 4.0f;
                if (mode == 2) exposure.manual_ev100 -= 4.0f;
                if (mode == 4) exposure.compensation_ev = 8.0f;
                fixture.world.environment.source = sky_source_mode::hdri;
                fixture.world.environment.hdri_texture = checker;
                const auto result =
                    fixture.capture(0.0f, false,
                                    {render_capture_channel::scene_color, render_capture_channel::temporal_color,
                                     render_capture_channel::output_color});
                REQUIRE(result.profile.temporal.history_valid);
                unsigned measured = 0, blended = 0, rejected = 0;
                for (unsigned y = 1; y < 63; ++y)
                    for (unsigned x = 1; x < 63; ++x)
                    {
                        const auto pixel = y * 64 + x;
                        const float current = hdr_pixel(result, pixel)[0] / scale;
                        float low = current, high = current;
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                const float neighbor = hdr_pixel(result, pixel + dy * 64 + dx)[0] / scale;
                                low = std::min(low, neighbor);
                                high = std::max(high, neighbor);
                            }
                        if (low > 0.99f || high < 1.01f || std::abs(current - 1.0f) < 0.1f) continue;
                        const float reactive =
                            std::round(
                                std::clamp((current * scale * result.exposure_multiplier - 1.0f) * 0.25f, 0.0f, 1.0f) *
                                255) /
                            255;
                        const float weight = 0.45f * (1.0f - reactive);
                        const float expected = current * (1.0f - weight) + weight;
                        const float actual =
                            hdr_pixel(result, pixel, render_capture_channel::temporal_color)[0] / scale;
                        // Vulkan permits either adjacent integer for float-to-UNORM
                        // conversion. Propagate one R8 mask step into color error.
                        const float mask_error = 0.45f * std::abs(current - 1.0f) / 255.0f;
                        REQUIRE(actual ==
                                Catch::Approx(expected).margin(mask_error + (half_precision ? 0.003f : 0.0002f)));
                        if (weight > 0.1f) ++blended;
                        if (weight == 0.0f) ++rejected;
                        ++measured;
                    }
                REQUIRE(measured > 100);
                if (mode == 4)
                    CHECK(rejected == measured);
                else
                    CHECK(blended > 100);
                // The output must use this same frame's exposure, exactly once.
                const float resolved = hdr_pixel(result, 2080, render_capture_channel::temporal_color)[0];
                check_neutral_output(result, 2080, resolved);
            }
        }
    }
}

TEST_CASE("Vulkan metering is independent of temporal history and sharpening",
          "[gpu][capture][calibration][temporal-exposure]")
{
    capture_fixture reference(false, anti_aliasing_method::disabled);
    capture_fixture temporal(false, anti_aliasing_method::taa, render_quality_tier::medium, false,
                             {.sharpening = 1.0f});
    const auto run = [](capture_fixture& fixture)
    {
        constant_background(fixture, 128.0f);
        fixture.world.camera.exposure.mode = exposure_mode::automatic;
        fixture.render(0.0f);
        fixture.world.environment.source = sky_source_mode::hdri;
        fixture.world.environment.hdri_texture = fixture.service.create_texture(temporal_checker(128.0f));
        return calibration_capture(fixture);
    };
    const auto raw = run(reference);
    const auto filtered = run(temporal);
    REQUIRE(filtered.profile.temporal.history_valid);
    CHECK(filtered.metered_ev100 == Catch::Approx(raw.metered_ev100).margin(0.0001f));
    CHECK(filtered.metered_sample_weight == raw.metered_sample_weight);
    for (unsigned pixel = 0; pixel < 4096; ++pixel)
        CHECK(hdr_pixel(filtered, pixel)[0] == Catch::Approx(hdr_pixel(raw, pixel)[0]).epsilon(0.0001f));
}

TEST_CASE("Vulkan exposure resets on orientation and projection cuts without camera translation",
          "[gpu][capture][calibration][temporal-exposure]")
{
    for (const auto aa : {anti_aliasing_method::disabled, anti_aliasing_method::taa})
    {
        capture_fixture fixture(false, aa);
        auto& exposure = fixture.world.camera.exposure;
        exposure.mode = exposure_mode::automatic;
        exposure.brighten_speed = exposure.darken_speed = 0.0f;
        constant_background(fixture, 1.0f);
        CHECK(calibration_capture(fixture).exposure_ev100 == Catch::Approx(3.0f).margin(0.056f));
        constant_background(fixture, 4096.0f);
        CHECK(calibration_capture(fixture).exposure_ev100 == Catch::Approx(3.0f).margin(0.056f));
        fixture.world.camera.forward = {1.0f, 0.0f, 0.0f};
        const auto rotated = calibration_capture(fixture);
        CHECK(rotated.exposure_ev100 == Catch::Approx(15.0f).margin(0.056f));
        CHECK_FALSE(rotated.profile.temporal.history_valid);
        constant_background(fixture, 1.0f);
        CHECK(calibration_capture(fixture).exposure_ev100 == Catch::Approx(15.0f).margin(0.056f));
        fixture.world.camera.projection(0, 0) *= 2.0f;
        const auto projected = calibration_capture(fixture);
        CHECK(projected.exposure_ev100 == Catch::Approx(3.0f).margin(0.056f));
        CHECK_FALSE(projected.profile.temporal.history_valid);
    }
}

#endif
#endif
