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
#if defined(ARC_CAPTURE_MATERIAL_COMPILER)
#include <arc/render_tools/render_tools.h>
#endif

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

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

    explicit capture_fixture(bool gpu_driven = false)
        : service(renderer_config{.quality = render_quality_tier::medium,
                                  .path = render_path::deferred,
                                  .anti_aliasing = anti_aliasing_method::taa,
                                  .force_disable_gpu_driven = !gpu_driven})
    {
        window = CreateWindowExW(0, L"STATIC", L"ARC graphics regression", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr,
                                 GetModuleHandleW(nullptr), nullptr);
        REQUIRE(window != nullptr);
        vulkan::vulkan_backend_config config;
        config.enable_validation = true;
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

    render_frame_capture_result capture(float delta = 0.0f)
    {
        const auto id = frame + 1;
        service.request_frame_capture({id,
                                       {render_capture_channel::output_color, render_capture_channel::scene_color,
                                        render_capture_channel::linear_depth, render_capture_channel::world_normal,
                                        render_capture_channel::object_id, render_capture_channel::motion_vectors,
                                        render_capture_channel::temporal_confidence}});
        render(delta);
        for (unsigned attempt = 0; attempt < 8; ++attempt)
        {
            const auto result = service.last_frame_capture();
            if (result.available && result.capture_id == id)
            {
                REQUIRE(result.succeeded);
                REQUIRE(result.images.size() == 7);
                REQUIRE(result.diagnostics.empty());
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
material_descriptor compiled_material(bool view_normal = false)
{
    tools::slang_shader_compiler compiler;
    if (!compiler.available()) SKIP("Pinned Slang is required for compiled material capture coverage");
    const auto evaluator = tools::make_custom_material_evaluator(
        view_normal ? "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { return "
                      "arcDefaultSurface(normalize(input.viewWS)); }"
                    : "ArcSurfaceData arc_evaluate_material(ArcSurfaceInput input) { return "
                      "arcDefaultSurface(input.normalWS); }");
    REQUIRE(evaluator);
    material_descriptor material;
    const auto generated = tools::generate_material_pass_slang(evaluator.value(), material, material_pass::gbuffer);
    REQUIRE(generated);
    shader_compile_request request{.source_path = "graphics-correctness.generated.slang",
                                   .source_override = generated.value().source,
                                   .entry_point = generated.value().entry_point,
                                   .profile = "spirv_1_5",
                                   .domain = shader_domain::surface,
                                   .stage = shader_stage::fragment,
                                   .target = shader_target::spirv,
                                   .required_passes = {material_pass::gbuffer}};
    auto compiled = compiler.compile(request);
    INFO((compiled.has_value() ? "compiled" : compiled.error().message));
    REQUIRE(compiled);
    auto program = std::make_shared<material_runtime_program>();
    program->passes.push_back({material_pass::gbuffer, generated.value().permutation, std::move(compiled).value()});
    material.runtime_program = std::move(program);
    return material;
}
#endif
} // namespace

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
        for (std::size_t i = 0; i < hdr.data.size(); i += 2)
            (void)half(hdr.data.data() + i);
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

TEST_CASE("Vulkan exposure adapts equally over equal presentation time at 30 60 and 120 FPS", "[gpu][capture]")
{
    std::vector<float> values;
    for (const unsigned fps : {30u, 60u, 120u})
    {
        capture_fixture fixture;
        const auto initial = fixture.capture();
        CHECK(initial.exposure_ev100 == Catch::Approx(0.0f));
        fixture.world.camera.exposure.manual_ev100 = 4.0f;
        for (unsigned frame = 0; frame < fps; ++frame)
            fixture.render(1.0f / fps);
        const auto result = fixture.capture();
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
#endif
