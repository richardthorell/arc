#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "windows_vulkan_presenter.h"

#if ARC_WINDOWS_HAS_VULKAN
#define VK_USE_PLATFORM_WIN32_KHR

#include <arc/project/runtime_render_resources.h>
#include <arc/project/runtime_light_resources.h>
#include <arc/project/runtime_render_control.h>
#include <arc/project/runtime_animation_service.h>
#include <arc/render/cooked_material.h>
#include <arc/render/cooked_material_instance.h>
#include <arc/render/cooked_material_texture_bindings.h>
#include <arc/render/render_graph.h>
#include <arc/render/vulkan/vulkan_backend.h>
#include <arc/scene/render_scene.h>
#include <arc/scene/camera.h>

#include <windows.h>
#include <map>
#include <set>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <utility>
#include <vector>

namespace arc::platform::windows
{
namespace
{
void write_render_smoke_stage(std::string_view stage)
{
    const DWORD length = GetEnvironmentVariableW(L"ARC_CI_SMOKE_LOG", nullptr, 0);
    if (length <= 1 || length > 32768) return;
    std::wstring path(length, L'\0');
    const DWORD actual = GetEnvironmentVariableW(L"ARC_CI_SMOKE_LOG", path.data(), length);
    if (actual == 0 || actual >= length) return;
    path.resize(actual);
    std::ofstream output(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
    if (output) output << stage << '\n';
}

bool create_win32_surface(VkInstance instance, PFN_vkGetInstanceProcAddr get_proc, VkSurfaceKHR* surface,
                          void* user_data)
{
    if (!get_proc || !user_data) return false;
    const auto create_surface =
        reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(get_proc(instance, "vkCreateWin32SurfaceKHR"));
    if (!create_surface) return false;
    VkWin32SurfaceCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    info.hinstance = GetModuleHandleW(nullptr);
    info.hwnd = static_cast<HWND>(user_data);
    return create_surface(instance, &info, nullptr, surface) == VK_SUCCESS;
}
} // namespace

windows_vulkan_presenter::~windows_vulkan_presenter() noexcept
{
    shutdown();
}

std::string windows_vulkan_presenter::initialize(void* native_window, project::packaged_runtime_session& session)
{
    shutdown();
    if (!native_window) return "Windows Vulkan presenter requires a native window";
    auto* runtime = session.runtime();
    if (!runtime || runtime->worlds().ordered_worlds().empty()) return "Packaged runtime has no startup world";
    if (session.scenes().empty()) return "Packaged runtime has no presentation scene";
    auto* world = runtime->worlds().find(session.scenes().front().world);
    if (!world) return "Packaged runtime startup world is unavailable";

    render::vulkan::vulkan_backend_config backend_config;
    if (session.boot().launch.host.benchmark)
        backend_config.enable_validation = session.boot().launch.host.benchmark->capture_directory.has_value();
    backend_config.instance_extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
    backend_config.create_surface = create_win32_surface;
    backend_config.surface_user_data = native_window;
    backend_config.viewport_output = render::viewport_output_type::native_window;
    auto created = render::vulkan::create_vulkan_backend(backend_config);
    if (!created) return created.error().message;

    render::renderer_config config;
    renderer_ = std::make_unique<render::renderer>(config);
    renderer_->set_platform_capabilities({.family = framework::platform_family::windows,
                                          .form_factor = framework::device_form_factor::desktop,
                                          .window_system = true,
                                          .high_dpi = true});
    renderer_->set_backend(std::move(created).value());
    session_ = &session;
    active_.world = world->id();
    if (auto error = hydrate_scene(*world, session.scenes().front(), active_); !error.empty())
    {
        shutdown();
        return error;
    }
    if (!session.attach_presenter(*this))
    {
        shutdown();
        return "Packaged runtime already has a scene presenter";
    }
    return {};
}

std::string windows_vulkan_presenter::hydrate_scene(framework::runtime_world& world,
                                                    const project::packaged_scene_payload& payload,
                                                    scene_residency& resident)
{
    if (!renderer_ || !session_) return "Windows Vulkan presenter is not initialized";
    auto* controls =
        session_->runtime()->services().find<project::runtime_render_control>(project::runtime_render_control_id);
    if (!controls || !controls->attach(world, *renderer_)) return "Cannot attach runtime render controls";
    auto* animation =
        session_->runtime()->services().find<project::runtime_animation_service>(project::runtime_animation_service_id);
    if (!animation || !animation->attach(world, *renderer_)) return "Cannot attach runtime animation";
    resident.bindings = payload.render_bindings;
    auto* catalog = session_->catalog();
    if (!catalog) return "Packaged runtime catalog is unavailable";
    auto lights = project::decode_cooked_light_assets(*catalog, world.entities());
    if (!lights) return lights.error();
    if (auto error = scene::hydrate_cooked_scene_textures(*renderer_, lights.value(), resident.light_textures);
        !error.empty())
        return error;
    scene::bind_scene_light_assets(world.entities(), resident.light_textures);
    if (payload.render_bindings.empty()) return {};
    auto decoded = project::decode_scene_render_resources(*catalog, payload.render_bindings);
    if (!decoded) return decoded.error();

    std::vector<scene::cooked_mesh_upload> meshes;
    std::vector<scene::cooked_texture_upload> textures;
    std::vector<scene::cooked_material_upload> materials;
    std::set<assets::asset_guid> uploaded_textures;
    for (auto& resource : decoded.value())
    {
        meshes.push_back({.entity = resource.entity, .shared_mesh = resource.mesh});
        for (auto& [guid, texture] : resource.textures)
            if (uploaded_textures.insert(guid).second) textures.push_back({.asset = guid, .texture = *texture});
    }
    if (auto error = scene::hydrate_cooked_scene_textures(*renderer_, textures, resident.textures); !error.empty())
        return error;

    std::map<assets::asset_guid, render::material_descriptor> descriptors;
    std::vector<std::pair<assets::asset_guid, render::texture_handle>> resolved_textures;
    resolved_textures.reserve(resident.textures.size());
    for (const auto& texture : resident.textures)
        resolved_textures.emplace_back(texture.asset, texture.handle);
    for (auto& resource : decoded.value())
    {
        if (!resource.material) continue;
        if (const auto cached = descriptors.find(resource.material_guid); cached != descriptors.end())
        {
            materials.push_back({.entity = resource.entity,
                                 .material = resource.material_guid,
                                 .program_asset = resource.shader_material_guid,
                                 .descriptor = cached->second});
            continue;
        }
        auto program = render::realize_cooked_material_program(*resource.material, *resource.material_shaders);
        if (!program) return program.error();
        auto descriptor = render::make_cooked_material_descriptor(
            *resource.material, std::make_shared<render::material_runtime_program>(std::move(program).value()));
        if (!descriptor) return descriptor.error();
        if (!resource.material_textures) return "Cooked material has no texture binding manifest";
        auto bound = render::bind_cooked_material_textures(std::move(descriptor).value(), *resource.material_textures,
                                                           resolved_textures);
        if (!bound) return bound.error();
        if (resource.instance)
        {
            auto applied = render::apply_cooked_material_instance_values(std::move(bound).value(), *resource.instance);
            if (!applied) return applied.error();
            bound = std::move(applied);
        }
        else
            bound.value().name = assets::to_string(resource.material_guid);
        descriptors.emplace(resource.material_guid, bound.value());
        materials.push_back({.entity = resource.entity,
                             .material = resource.material_guid,
                             .program_asset = resource.shader_material_guid,
                             .descriptor = std::move(bound).value()});
    }

    if (auto error = scene::hydrate_cooked_scene_materials(world.entities(), *renderer_, materials, resident.materials);
        !error.empty())
        return error;
    if (auto error = scene::hydrate_cooked_scene_meshes(world.entities(), *renderer_, meshes, resident.meshes);
        !error.empty())
        return error;

    if (std::any_of(decoded.value().begin(), decoded.value().end(),
                    [](const auto& resource) { return resource.procedural_primitive && !resource.material; }))
    {
        render::texture_data checker;
        checker.name = "Default Runtime Checker";
        checker.width = 8;
        checker.height = 8;
        checker.pixels.resize(checker.width * checker.height * 4u);
        for (std::uint32_t y = 0; y < checker.height; ++y)
            for (std::uint32_t x = 0; x < checker.width; ++x)
            {
                const auto value = static_cast<std::byte>(((x + y) & 1u) != 0u ? 176u : 74u);
                const auto offset = (y * checker.width + x) * 4u;
                checker.pixels[offset] = value;
                checker.pixels[offset + 1u] = value;
                checker.pixels[offset + 2u] = value;
                checker.pixels[offset + 3u] = std::byte{255};
            }
        resident.primitive_texture = renderer_->create_texture(std::move(checker));
        if (!resident.primitive_texture.valid()) return "Cannot create the runtime primitive checker texture";
        render::material_descriptor material;
        material.name = "Default Runtime Primitive Material";
        material.base_color = math::vector4f::one;
        material.base_color_texture = resident.primitive_texture;
        material.roughness = 0.62f;
        resident.primitive_material = renderer_->create_material(std::move(material));
        if (!resident.primitive_material.valid()) return "Cannot create the runtime primitive material";
        for (const auto& resource : decoded.value())
        {
            if (!resource.procedural_primitive || resource.material) continue;
            for (const auto entity : world.entities().entities())
            {
                const auto* id = world.entities().try_get<ecs::persistent_id_component>(entity);
                if (!id || id->value != resource.entity) continue;
                auto* mesh = world.entities().try_get<scene::mesh_renderer_component>(entity);
                if (mesh) mesh->material = resident.primitive_material;
                break;
            }
        }
    }
    return {};
}

std::string windows_vulkan_presenter::present(std::uint32_t width, std::uint32_t height, float delta_seconds)
{
    const auto started = std::chrono::steady_clock::now();
    if (!renderer_ || width == 0 || height == 0) return {};
    // Keep first-frame startup diagnostics, but do not truncate/write a progress
    // file four times per measured benchmark frame.
    const bool log_stage = !session_->boot().launch.host.benchmark || frame_index_ == 0;
    auto* world = session_ && session_->runtime() ? session_->runtime()->worlds().find(active_.world) : nullptr;
    if (!world) return "Packaged presentation world is unavailable";
    session_->runtime()
        ->services()
        .find<project::runtime_render_control>(project::runtime_render_control_id)
        ->collect(world->id());
    if (log_stage) write_render_smoke_stage("extracting packaged scene frame");
    const auto extracted = scene::render_scene(world->entities(), *renderer_, width, height,
                                               render::render_mode::shaded, render::mesh_visualization_mode::standard,
                                               render::editor_overlay_mode::none, true, {}, delta_seconds);
    const auto extracted_at = std::chrono::steady_clock::now();
    presentation_work_.extraction_ms = std::chrono::duration<double, std::milli>(extracted_at - started).count();
    presentation_work_.scene_submitted_draws = extracted.submitted_draw_count;
    if (log_stage) write_render_smoke_stage("submitting packaged scene frame");
    if (extracted.camera_found)
    {
        auto view_config = renderer_->resolved_config();
        const auto camera = scene::find_active_camera(world->entities());
        const auto* settings = world->entities().try_get<scene::camera_component>(camera);
        if (settings && settings->anti_aliasing != render::camera_anti_aliasing_override::inherit)
        {
            view_config.requested_anti_aliasing = static_cast<render::anti_aliasing_method>(settings->anti_aliasing);
            view_config.anti_aliasing = renderer_->resolve_view_anti_aliasing(view_config.requested_anti_aliasing);
            view_config.features.anti_aliasing = view_config.anti_aliasing;
            view_config.features.fxaa = view_config.anti_aliasing == render::anti_aliasing_method::fxaa;
            view_config.features.temporal_antialiasing =
                view_config.anti_aliasing == render::anti_aliasing_method::taa ||
                view_config.anti_aliasing == render::anti_aliasing_method::taau;
            view_config.features.temporal_upscaling = view_config.anti_aliasing == render::anti_aliasing_method::taau;
        }
        const auto graph = render::make_scene_draw_graph("runtime", view_config, false, extracted.environment);
        auto submitted = renderer_->render_frame(++frame_index_, graph);
        if (!submitted) return submitted.error().message;
    }
    else
    {
        auto graph = render::make_clear_present_graph("runtime");
        render::render_graph_compile_options options;
        options.output_extent = {.width = width, .height = height};
        options.render_extent = options.output_extent;
        options.frame_index = frame_index_;
        auto compiled = graph.compile(options);
        if (!compiled) return compiled.error().message;
        render::render_frame_packet packet;
        packet.frame_index = ++frame_index_;
        auto submitted = renderer_->backend()->submit(packet, compiled.value());
        if (!submitted) return submitted.error().message;
    }
    const auto submitted_at = std::chrono::steady_clock::now();
    presentation_work_.submission_ms = std::chrono::duration<double, std::milli>(submitted_at - extracted_at).count();
    if (log_stage) write_render_smoke_stage("presenting packaged surface frame");
    auto presented = renderer_->backend()->present_surface_frame(width, height);
    if (!presented && presented.error().code != render::surface_frame_error_code::out_of_date)
        return presented.error().message;
    if (log_stage) write_render_smoke_stage("packaged surface frame presented");
    presentation_work_.backend_present_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submitted_at).count();
    present_milliseconds_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    return {};
}

project::project_status windows_vulkan_presenter::refresh_materials()
{
    const auto fail = [](std::string message)
    {
        return project::project_status::failure({.code = project::project_error_code::invalid_scene,
                                                 .field = "content.material",
                                                 .message = std::move(message)});
    };
    auto* world = session_ && session_->runtime() ? session_->runtime()->worlds().find(active_.world) : nullptr;
    if (!world || !renderer_ || !session_->catalog()) return fail("Material presentation is unavailable");
    auto decoded = project::decode_scene_render_resources(*session_->catalog(), active_.bindings);
    if (!decoded) return fail(decoded.error());
    std::vector<std::pair<assets::asset_guid, render::texture_handle>> textures;
    for (const auto& texture : active_.textures)
        textures.emplace_back(texture.asset, texture.handle);
    struct replacement
    {
        render::material_handle handle;
        render::material_descriptor before, after;
    };
    std::vector<replacement> replacements;
    for (const auto& resource : decoded.value())
    {
        if (!resource.material) continue;
        const auto resident =
            std::find_if(active_.materials.begin(), active_.materials.end(),
                         [&](const auto& value)
                         {
                             const auto* id =
                                 std::as_const(world->entities()).try_get<ecs::persistent_id_component>(value.entity);
                             return id && id->value == resource.entity;
                         });
        if (resident == active_.materials.end()) return fail("Live material owner no longer exists; restart Play");
        if (std::any_of(replacements.begin(), replacements.end(),
                        [&](const auto& value) { return value.handle == resident->handle; }))
            continue;
        const auto* current = renderer_->material_data_for(resident->handle);
        if (!current || !current->runtime_program || !resource.material_textures)
            return fail("Live material residency is stale");
        // Shader bytes and texture artifacts are unchanged by the generation
        // policy. Revalidate metadata and bind textures on a fresh program so
        // repeated generations cannot accumulate the prior texture bindings.
        auto verified = render::realize_cooked_material_program(*resource.material, *resource.material_shaders);
        if (!verified) return fail(verified.error());
        const auto& program = verified.value();
        const auto& prior = *current->runtime_program;
        if (program.contract_version != prior.contract_version || program.material_abi != prior.material_abi ||
            program.parameter_block_size != prior.parameter_block_size ||
            program.parameters.size() != prior.parameters.size() ||
            program.parameter_defaults != prior.parameter_defaults || program.passes.size() != prior.passes.size())
            return fail("Material program contract changed; restart Play");
        for (std::size_t index = 0; index < program.parameters.size(); ++index)
        {
            const auto& next = program.parameters[index];
            const auto& old = prior.parameters[index];
            if (next.id != old.id || next.type != old.type || next.offset != old.offset || next.size != old.size ||
                next.default_value != old.default_value || next.has_range != old.has_range ||
                next.minimum != old.minimum || next.maximum != old.maximum)
                return fail("Material parameter layout changed; restart Play");
        }
        for (std::size_t index = 0; index < program.passes.size(); ++index)
        {
            const auto& next = program.passes[index];
            const auto& old = prior.passes[index];
            if (next.pass != old.pass || next.permutation != old.permutation ||
                next.virtual_shadow_sampling != old.virtual_shadow_sampling ||
                next.compiled.build_hash != old.compiled.build_hash)
                return fail("Material pass contract changed; restart Play");
        }
        auto descriptor = render::make_cooked_material_descriptor(
            *resource.material, std::make_shared<render::material_runtime_program>(std::move(verified).value()));
        if (!descriptor) return fail(descriptor.error());
        auto bound =
            render::bind_cooked_material_textures(std::move(descriptor).value(), *resource.material_textures, textures);
        if (!bound) return fail(bound.error());
        if (resource.instance)
        {
            auto applied = render::apply_cooked_material_instance_values(std::move(bound).value(), *resource.instance);
            if (!applied) return fail(applied.error());
            bound = std::move(applied);
        }
        auto& next = bound.value();
        if (next.domain != current->domain || next.shading_model != current->shading_model ||
            next.alpha_mode != current->alpha_mode || next.double_sided != current->double_sided ||
            next.runtime_textures != current->runtime_textures || next.shader_package != current->shader_package ||
            next.shader_permutation != current->shader_permutation)
            return fail("Live material routing or texture changes require a Play restart");
        next.name = current->name;
        replacements.push_back({resident->handle, *current, std::move(next)});
    }
    // All validation precedes uploads; handles remain stable for prefabs and
    // project-owned references sharing these materials.
    std::size_t applied{};
    try
    {
        for (; applied < replacements.size(); ++applied)
            if (!renderer_->update_material(replacements[applied].handle, replacements[applied].after))
                throw std::runtime_error("Material handle expired during iteration");
    }
    catch (const std::exception& error)
    {
        for (std::size_t index = 0; index <= applied && index < replacements.size(); ++index)
            static_cast<void>(
                renderer_->update_material(replacements[index].handle, std::move(replacements[index].before)));
        return fail(error.what());
    }
    return project::project_status::success();
}

project::project_status windows_vulkan_presenter::prepare(framework::runtime_world_id previous,
                                                          framework::runtime_world& next,
                                                          const project::packaged_scene_payload& payload)
{
    rollback();
    if (previous != active_.world) return project::project_status::success();
    pending_.world = next.id();
    if (auto error = hydrate_scene(next, payload, pending_); !error.empty())
        return project::project_status::failure({.code = project::project_error_code::invalid_scene,
                                                 .field = "scene.renderer",
                                                 .message = std::move(error)});
    return project::project_status::success();
}

void windows_vulkan_presenter::commit() noexcept
{
    if (!pending_.world.valid()) return;
    release_scene(active_);
    active_ = std::move(pending_);
    pending_ = {};
}

void windows_vulkan_presenter::rollback() noexcept
{
    release_scene(pending_);
}

void windows_vulkan_presenter::release_scene(scene_residency& resident) noexcept
{
    auto* world = session_ && session_->runtime() ? session_->runtime()->worlds().find(resident.world) : nullptr;
    if (session_ && session_->runtime())
        if (auto* animation = session_->runtime()->services().find<project::runtime_animation_service>(
                project::runtime_animation_service_id))
            animation->detach(resident.world);
    if (session_ && session_->runtime())
        if (auto* controls = session_->runtime()->services().find<project::runtime_render_control>(
                project::runtime_render_control_id))
            controls->detach(resident.world);
    if (renderer_)
    {
        if (world)
        {
            renderer_->release_world(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&world->entities())));
            scene::release_cooked_scene_materials(world->entities(), *renderer_, resident.materials);
            scene::release_cooked_scene_meshes(world->entities(), *renderer_, resident.meshes);
        }
        else
        {
            for (const auto& material : resident.materials)
                static_cast<void>(renderer_->destroy_material(material.handle));
            for (const auto& mesh : resident.meshes)
                static_cast<void>(renderer_->destroy_mesh(mesh.mesh));
        }
        static_cast<void>(renderer_->destroy_material(resident.primitive_material));
        static_cast<void>(renderer_->destroy_texture(resident.primitive_texture));
        scene::release_cooked_scene_textures(*renderer_, resident.textures);
        scene::release_cooked_scene_textures(*renderer_, resident.light_textures);
        if (world) scene::bind_scene_light_assets(world->entities(), {});
    }
    resident = {};
}

void windows_vulkan_presenter::release() noexcept
{
    rollback();
    release_scene(active_);
    session_ = nullptr;
}

void windows_vulkan_presenter::shutdown() noexcept
{
    if (session_) session_->detach_presenter(*this);
    release();
    renderer_.reset();
    session_ = nullptr;
}
} // namespace arc::platform::windows
#else
namespace arc::platform::windows
{
// Keep bootstrap-only smoke tests and non-rendering SDK builds available
// without Vulkan. A visible packaged client must report the missing backend.
windows_vulkan_presenter::~windows_vulkan_presenter() noexcept = default;

std::string windows_vulkan_presenter::initialize(void*, project::packaged_runtime_session&)
{
    return "Packaged Windows rendering requires an SDK built with ARC_BUILD_RENDER_VULKAN=ON";
}

std::string windows_vulkan_presenter::present(std::uint32_t, std::uint32_t, float)
{
    return "Packaged Windows Vulkan renderer is unavailable";
}

project::project_status windows_vulkan_presenter::prepare(framework::runtime_world_id, framework::runtime_world&,
                                                          const project::packaged_scene_payload&)
{
    return project::project_status::failure({.code = project::project_error_code::invalid_scene,
                                             .message = "Packaged Windows Vulkan renderer is unavailable"});
}
void windows_vulkan_presenter::commit() noexcept {}
void windows_vulkan_presenter::rollback() noexcept {}
void windows_vulkan_presenter::release() noexcept {}
project::project_status windows_vulkan_presenter::refresh_materials()
{
    return project::project_status::failure({.code = project::project_error_code::unsupported_platform,
                                             .message = "Packaged Windows Vulkan renderer is unavailable"});
}
void windows_vulkan_presenter::shutdown() noexcept {}
} // namespace arc::platform::windows
#endif
