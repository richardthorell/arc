#include "windows_graphics_smoke.h"

#include <arc/scene/camera.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/transforms.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace arc::platform::windows
{
namespace
{
framework::runtime_world* active_world(project::packaged_runtime_session& session)
{
    return session.runtime() && session.scenes().size() == 1
               ? session.runtime()->worlds().find(session.scenes().front().world)
               : nullptr;
}

std::string save_capture(const std::filesystem::path& directory, const std::string& name,
                         const render::render_frame_capture_result& captured)
{
    bool output{}, hdr{}, objects{};
    for (const auto& image : captured.images)
    {
        if (image.width != captured.camera.output_width || image.height != captured.camera.output_height)
            return "Graphics reference requires matching capture extents";
        if (image.channel == render::render_capture_channel::output_color)
        {
            if ((image.format != render::render_capture_format::rgba8_unorm &&
                 image.format != render::render_capture_format::bgra8_unorm) ||
                image.data.size() != static_cast<std::size_t>(image.width) * image.height * 4)
                return "Invalid graphics output capture";
            std::ofstream file(directory / (name + ".ppm"), std::ios::binary);
            file << "P6\n" << image.width << ' ' << image.height << "\n255\n";
            const bool bgra = image.format == render::render_capture_format::bgra8_unorm;
            for (std::size_t i = 0; i < image.data.size(); i += 4)
            {
                const char rgb[]{static_cast<char>(image.data[i + (bgra ? 2 : 0)]),
                                 static_cast<char>(image.data[i + 1]),
                                 static_cast<char>(image.data[i + (bgra ? 0 : 2)])};
                file.write(rgb, 3);
            }
            if (!file) return "Cannot write graphics output capture";
            output = true;
        }
        else if (image.channel == render::render_capture_channel::scene_color ||
                 image.channel == render::render_capture_channel::object_id)
        {
            const bool is_hdr = image.channel == render::render_capture_channel::scene_color;
            const bool full_hdr = is_hdr && image.format == render::render_capture_format::rgba32_float;
            const auto expected = is_hdr ? (full_hdr ? render::render_capture_format::rgba32_float
                                                     : render::render_capture_format::rgba16_float)
                                         : render::render_capture_format::r32_uint;
            if (image.format != expected || image.data.size() != static_cast<std::size_t>(image.width) * image.height *
                                                                     (is_hdr ? (full_hdr ? 16u : 8u) : 4u))
                return "Invalid graphics HDR/ObjectID capture";
            std::ofstream file(directory / (name + (is_hdr ? (full_hdr ? ".rgba32f" : ".rgba16f") : ".r32u")),
                               std::ios::binary);
            file.write(reinterpret_cast<const char*>(image.data.data()),
                       static_cast<std::streamsize>(image.data.size()));
            if (!file) return "Cannot write graphics HDR/ObjectID capture";
            if (is_hdr)
                hdr = true;
            else
                objects = true;
        }
    }
    return output && hdr && objects ? std::string{} : "Graphics capture is missing a required channel";
}
} // namespace

std::string windows_graphics_smoke::start(const std::filesystem::path& directory, windows_vulkan_presenter& presenter,
                                          project::packaged_runtime_session& session)
{
    directory_ = directory;
    script_.open(directory / "graphics.txt");
    timings_.open(directory / "timings.csv");
    if (!script_ || !timings_) return "Cannot open graphics script/metrics";
    timings_ << "stage,frame,capture,wall_ms,present_ms,profile_frame,gpu_pass_ms,aa,history_valid,render_width,render_"
                "height\n";
    presenter.configure_graphics_smoke();
    const auto& capabilities = presenter.capabilities();
    std::ofstream device(directory / "device.json");
    device << "{\"adapter\":" << std::quoted(capabilities.adapter_name)
           << ",\"driver\":" << std::quoted(capabilities.driver_name)
           << ",\"driverVersion\":" << capabilities.driver_version
           << ",\"gpuTimestamps\":" << (capabilities.gpu_timestamps ? "true" : "false") << "}\n";
    if (!device) return "Cannot write graphics device identity";
    return next(presenter, session);
}

std::string windows_graphics_smoke::next(windows_vulkan_presenter& presenter,
                                         project::packaged_runtime_session& session)
{
    std::string line;
    while (std::getline(script_, line))
    {
        if (line.empty() || line.front() == '#') continue;
        if (line == "finish")
        {
            timings_.close();
            std::ofstream report(directory_ / "result.json");
            report << "{\"graphicsStages\":" << stage_index_ << ",\"fixedDeltaSeconds\":0.0166666666666667}\n";
            if (!report || !timings_ || stage_index_ == 0) return "Cannot finish graphics metrics";
            finished_ = true;
            return {};
        }
        stage_ = {};
        std::istringstream input(line);
        if (!(input >> stage_.name >> stage_.frames >> stage_.position[0] >> stage_.position[1] >> stage_.position[2] >>
              stage_.target[0] >> stage_.target[1] >> stage_.target[2] >> stage_.automatic >> stage_.ev >>
              stage_.compensation >> stage_.aa >> stage_.shadows >> stage_.transparent >> stage_.light_scale >>
              stage_.capture) ||
            stage_.name.empty() || stage_.name.size() > 64 ||
            stage_.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string::npos ||
            stage_.frames < 32 || stage_.frames > 1200 || stage_.automatic < 0 || stage_.automatic > 1 ||
            stage_.aa < 0 || stage_.aa > 2 || stage_.shadows < 0 || stage_.shadows > 1 || stage_.transparent < 0 ||
            stage_.transparent > 3 || stage_.capture < 0 || stage_.capture > 1 || !std::isfinite(stage_.ev) ||
            std::abs(stage_.ev) > 20 || !std::isfinite(stage_.compensation) || std::abs(stage_.compensation) > 8 ||
            !std::isfinite(stage_.light_scale) || stage_.light_scale < 0 || stage_.light_scale > 4 ||
            ++stage_index_ > 64)
            return "Invalid graphics stage";
        std::string extra;
        if (input >> extra) return "Unexpected graphics stage field";
        auto* world = active_world(session);
        if (!world) return "Graphics smoke lost its world";
        auto& entities = world->entities();
        const auto camera = scene::find_active_camera(entities);
        auto* transform = entities.try_get<scene::transform_component>(camera);
        if (!transform) return "Graphics smoke needs an active camera";
        previous_position_ = stage_index_ == 1 ? stage_.position : transform->position;
        for (const auto entity : entities.entities())
        {
            if (auto* light = entities.try_get<scene::directional_light_component>(entity))
            {
                light->intensity = 85000.0f * stage_.light_scale;
                light->casts_shadows = stage_.shadows != 0;
                light->shadow.enabled = stage_.shadows != 0;
            }
            const auto* name = entities.try_get<scene::name_component>(entity);
            auto* mesh = entities.try_get<scene::mesh_renderer_component>(entity);
            if (name && mesh && (name->value == "Graphics Red" || name->value == "Graphics Blue"))
            {
                const auto* material = presenter.material(mesh->material);
                if (!material || material->alpha_mode != render::material_alpha_mode::blend ||
                    material->shading_model != render::material_shading_model::unlit)
                    return "Graphics pane lost its cooked blend/unlit material state";
                mesh->visible = (stage_.transparent & (name->value == "Graphics Red" ? 1 : 2)) != 0;
            }
        }
        auto* settings = entities.try_get<scene::camera_component>(camera);
        if (!settings) return "Graphics smoke lost its camera settings";
        settings->exposure.mode = stage_.automatic ? render::exposure_mode::automatic : render::exposure_mode::manual;
        settings->exposure.manual_ev100 = stage_.ev;
        settings->exposure.compensation_ev = stage_.compensation;
        settings->anti_aliasing = stage_.aa == 0   ? render::camera_anti_aliasing_override::disabled
                                  : stage_.aa == 1 ? render::camera_anti_aliasing_override::fxaa
                                                   : render::camera_anti_aliasing_override::taa;
        frame_ = capture_wait_ = 0;
        return pose(session, 0.0f);
    }
    return "Graphics script requires explicit finish";
}

std::string windows_graphics_smoke::pose(project::packaged_runtime_session& session, float fraction)
{
    auto* world = active_world(session);
    if (!world) return "Graphics smoke lost its world";
    auto& entities = world->entities();
    auto* transform = entities.try_get<scene::transform_component>(scene::find_active_camera(entities));
    if (!transform) return "Graphics smoke lost its camera";
    transform->position = previous_position_ + (stage_.position - previous_position_) * fraction;
    const math::vector3f direction = stage_.target - transform->position;
    const float horizontal = std::hypot(direction[0], direction[2]);
    if (!std::isfinite(horizontal) || !std::isfinite(direction[1]) || horizontal < 0.01f)
        return "Graphics camera pose is invalid";
    const float yaw = std::atan2(-direction[0], -direction[2]) * 0.5f;
    const float pitch = std::atan2(direction[1], horizontal) * 0.5f;
    transform->rotation = {std::cos(yaw) * std::sin(pitch), std::sin(yaw) * std::cos(pitch),
                           -std::sin(yaw) * std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
    transform->dirty = true;
    scene::update_world_transforms(entities);
    return {};
}

std::string windows_graphics_smoke::after_present(windows_vulkan_presenter& presenter,
                                                  project::packaged_runtime_session& session, double wall_seconds)
{
    if (finished_) return {};
    const auto profile = presenter.profile();
    if (frame_ < stage_.frames)
    {
        ++frame_;
        double gpu_ms{};
        for (const auto& pass : profile.pass_timings)
            gpu_ms += pass.milliseconds;
        timings_ << stage_.name << ',' << frame_ << ',' << stage_.capture << ',' << wall_seconds * 1000.0 << ','
                 << presenter.present_milliseconds() << ',' << profile.frame_index << ',' << gpu_ms << ','
                 << static_cast<unsigned>(profile.temporal.effective_method) << ',' << profile.temporal.history_valid
                 << ',' << profile.graph.view.render_extent.width << ',' << profile.graph.view.render_extent.height
                 << '\n';
    }
    if (frame_ < stage_.frames)
    {
        if (auto error = pose(session, static_cast<float>(frame_) / (stage_.frames - 1)); !error.empty()) return error;
        if (frame_ + 1 == stage_.frames && stage_.capture) presenter.request_graphics_capture(stage_index_);
        return {};
    }
    if (stage_.capture)
    {
        const auto captured = presenter.capture();
        if (!captured.available || captured.capture_id != stage_index_)
            return ++capture_wait_ <= 240 ? std::string{} : "Timed out waiting for graphics capture";
        if (!captured.succeeded) return "Graphics capture failed";
        if (auto error = save_capture(directory_, stage_.name, captured); !error.empty()) return error;
        const auto hdr_image = std::find_if(captured.images.begin(), captured.images.end(), [](const auto& image)
                                            { return image.channel == render::render_capture_channel::scene_color; });
        const char* hdr_format =
            hdr_image->format == render::render_capture_format::rgba32_float ? "rgba32f" : "rgba16f";
        std::ofstream report(directory_ / (stage_.name + ".json"));
        report << "{\"hdrFormat\":" << std::quoted(hdr_format) << ",\"frame\":" << captured.frame_index
               << ",\"width\":" << captured.camera.output_width << ",\"height\":" << captured.camera.output_height
               << ",\"renderWidth\":" << captured.camera.render_width
               << ",\"renderHeight\":" << captured.camera.render_height
               << ",\"aa\":" << static_cast<unsigned>(profile.temporal.effective_method)
               << ",\"historyValid\":" << (profile.temporal.history_valid ? "true" : "false")
               << ",\"shadowCascades\":" << profile.shadows.directional_cascade_count
               << ",\"virtualShadowPages\":" << profile.shadows.virtual_resident_pages
               << ",\"transparentRecords\":" << profile.gpu_scene.transparent_records << ",\"camera\":["
               << captured.camera.position[0] << ',' << captured.camera.position[1] << ','
               << captured.camera.position[2] << "],\"objects\":[";
        auto* world = active_world(session);
        bool first = true;
        for (const auto& object : captured.objects)
        {
            const ecs::entity entity{object.object.index, object.object.generation};
            const auto* name = world->entities().try_get<scene::name_component>(entity);
            if (!first) report << ',';
            first = false;
            report << "{\"id\":" << object.encoded_id << ",\"name\":" << std::quoted(name ? name->value : "") << '}';
        }
        report << "]}\n";
        if (!report) return "Cannot write graphics capture metadata";
    }
    return next(presenter, session);
}
} // namespace arc::platform::windows
