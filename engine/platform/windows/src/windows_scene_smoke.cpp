#include "windows_scene_smoke.h"

#include <arc/scene/camera.h>
#include <arc/scene/components.h>
#include <arc/scene/hierarchy.h>
#include <arc/scene/transforms.h>

#include <windows.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>

namespace arc::platform::windows
{
std::string windows_scene_smoke::start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session,
                                       bool first_frame_only)
{
    if (session.scenes().size() != 1) return "Scene smoke requires one startup scene";
    first_frame_only_ = first_frame_only;
    for (const auto& binding : session.scenes().front().render_bindings)
    {
        if (!observed_entity_.valid()) observed_entity_ = binding.entity;
        if (!binding.procedural_primitive && binding.source.resolved() &&
            binding.material.expected_type == assets::asset_types::material_instance)
        {
            observed_entity_ = binding.entity;
            imported_instance_ = true;
            break;
        }
    }
    if (!observed_entity_.valid()) return "Scene smoke has no bound mesh";
    const auto length = GetEnvironmentVariableW(L"ARC_CI_SMOKE_CAPTURE_DIR", nullptr, 0);
    if (length <= 1 || length > 32768) return "Scene smoke requires ARC_CI_SMOKE_CAPTURE_DIR";
    std::wstring path(length, L'\0');
    const auto actual = GetEnvironmentVariableW(L"ARC_CI_SMOKE_CAPTURE_DIR", path.data(), length);
    if (actual == 0 || actual >= length) return "Cannot read scene smoke capture directory";
    path.resize(actual);
    directory_ = path;
    std::error_code error;
    std::filesystem::create_directories(directory_, error);
    if (error) return "Cannot create scene smoke capture directory";
    features_ = std::filesystem::exists(directory_ / "features.txt");
    material_iteration_ = first_frame_only_ && std::filesystem::exists(directory_ / "material-iteration.txt");
    if (material_iteration_)
    {
        // Compare saved material colors with stable sampling/exposure. Temporal
        // convergence and dynamic resolution belong to the separate graphics run.
        presenter.configure_graphics_smoke();
        auto* world = session.runtime()->worlds().find(session.scenes().front().world);
        if (!world) return "Material smoke lost its startup world";
        auto& entities = world->entities();
        auto* camera = entities.try_get<scene::camera_component>(scene::find_active_camera(entities));
        if (!camera) return "Material smoke requires an active camera";
        camera->anti_aliasing = render::camera_anti_aliasing_override::disabled;
        camera->exposure.mode = render::exposure_mode::manual;
    }
    if (!first_frame_only_ && std::filesystem::exists(directory_ / "graphics.txt"))
    {
        graphics_ = true;
        return graphics_check_.start(directory_, presenter, session);
    }
    if (!first_frame_only_ && std::filesystem::exists(directory_ / "input.txt"))
    {
        input_script_.open(directory_ / "input.txt");
        if (!input_script_) return "Cannot open packaged input script";
    }
    presenter.request_capture(capture_id_);
    return {};
}

std::string windows_scene_smoke::after_present(void* native_window, windows_vulkan_presenter& presenter,
                                               project::packaged_runtime_session& session, double wall_seconds)
{
    if (graphics_) return graphics_check_.after_present(presenter, session, wall_seconds);
    if (material_iteration_)
    {
        const auto state = session.material_iteration_status();
        if (state.active_generation != material_status_generation_ ||
            state.attempted_generation != material_status_attempt_ ||
            state.rejected_generations != material_status_rejected_)
        {
            std::ofstream status(directory_ / "material-status.json");
            status << "{\"activeGeneration\":" << state.active_generation
                   << ",\"attemptedGeneration\":" << state.attempted_generation
                   << ",\"rejectedGenerations\":" << state.rejected_generations
                   << ",\"message\":" << std::quoted(state.message) << "}\n";
            if (!status) return "Cannot write material iteration status";
            material_status_generation_ = state.active_generation;
            material_status_attempt_ = state.attempted_generation;
            material_status_rejected_ = state.rejected_generations;
        }
        if (first_frame_written_)
        {
            std::ifstream request(directory_ / "material-capture.txt");
            std::uint64_t requested{};
            if (request >> requested && requested > capture_id_ && requested <= 64)
            {
                capture_id_ = requested;
                first_frame_written_ = false;
                frames_ = 0;
                presenter.request_capture(capture_id_);
            }
            return {};
        }
    }
    else if (first_frame_only_ && first_frame_written_)
        return {};
    if (wait_frames_ > 0)
    {
        if (--wait_frames_ == 0) presenter.request_capture(capture_id_);
        return {};
    }
    if (++frames_ > 240) return "Timed out waiting for packaged GPU frame capture";
    const auto captured = presenter.capture();
    if (!captured.available || captured.capture_id != capture_id_) return {};
    if (!captured.succeeded) return "Packaged GPU frame capture failed";
    const auto color = std::find_if(captured.images.begin(), captured.images.end(), [](const auto& image)
                                    { return image.channel == render::render_capture_channel::output_color; });
    const auto objects = std::find_if(captured.images.begin(), captured.images.end(), [](const auto& image)
                                      { return image.channel == render::render_capture_channel::object_id; });
    if (color == captured.images.end() || objects == captured.images.end()) return "Capture lacks color or object IDs";
    if ((color->format != render::render_capture_format::rgba8_unorm &&
         color->format != render::render_capture_format::bgra8_unorm) ||
        color->data.size() != static_cast<std::size_t>(color->width) * color->height * 4 ||
        objects->format != render::render_capture_format::r32_uint || objects->width == 0 || objects->height == 0 ||
        objects->width != color->width || objects->height != color->height ||
        objects->data.size() != static_cast<std::size_t>(objects->width) * objects->height * 4)
        return "Capture has an unsupported pixel layout";
    std::size_t geometry_pixels{};
    for (std::size_t offset = 0; offset < objects->data.size(); offset += 4)
    {
        std::uint32_t id{};
        std::memcpy(&id, objects->data.data() + offset, sizeof(id));
        if (std::any_of(captured.objects.begin(), captured.objects.end(),
                        [id](const auto& object) { return object.encoded_id == id && object.object.valid(); }))
            ++geometry_pixels;
    }
    const auto resources = presenter.resources();
    const auto ui = presenter.ui_profile();
    if (ui.failed) return "Packaged UI rendering failed";
    std::ofstream ui_report(directory_ / ("ui-" + std::to_string(capture_id_) + ".json"));
    ui_report << "{\"drawCalls\":" << ui.draw_calls << ",\"vertices\":" << ui.vertices
              << ",\"residentImages\":" << ui.resident_images
              << ",\"cpuPresentMilliseconds\":" << presenter.present_milliseconds() << "}\n";
    ui_report.close();
    if (!ui_report) return "Cannot write UI frame metrics";
    std::ofstream image(directory_ / ("frame-" + std::to_string(capture_id_) + ".ppm"), std::ios::binary);
    image << "P6\n" << color->width << ' ' << color->height << "\n255\n";
    for (std::size_t offset = 0; offset < color->data.size(); offset += 4)
    {
        const bool bgra = color->format == render::render_capture_format::bgra8_unorm;
        const char rgb[]{static_cast<char>(color->data[offset + (bgra ? 2 : 0)]),
                         static_cast<char>(color->data[offset + 1]),
                         static_cast<char>(color->data[offset + (bgra ? 0 : 2)])};
        image.write(rgb, 3);
    }
    image.close();
    if (!image) return "Cannot write packaged frame capture";
    if (features_)
    {
        std::ofstream ids(directory_ / ("objects-" + std::to_string(capture_id_) + ".bin"), std::ios::binary);
        ids.write(reinterpret_cast<const char*>(objects->data.data()),
                  static_cast<std::streamsize>(objects->data.size()));
        std::ofstream names(directory_ / ("objects-" + std::to_string(capture_id_) + ".json"));
        names << "[";
        bool first = true;
        const auto* captured_world = session.runtime()->worlds().find(session.scenes().front().world);
        for (const auto& mapping : captured.objects)
        {
            const ecs::entity entity{mapping.object.index, mapping.object.generation};
            const auto* name =
                captured_world ? captured_world->entities().try_get<scene::name_component>(entity) : nullptr;
            if (!name) continue;
            if (!first) names << ',';
            first = false;
            names << "{\"id\":" << mapping.encoded_id << ",\"name\":" << std::quoted(name->value) << "}";
        }
        names << "]\n";
        if (!ids || !names) return "Cannot write feature object evidence";
    }
    if (material_iteration_ && capture_id_ > 1)
    {
        const auto state = session.material_iteration_status();
        std::ofstream report(directory_ / ("material-frame-" + std::to_string(capture_id_) + ".json"));
        report << "{\"activeGeneration\":" << state.active_generation
               << ",\"rejectedGenerations\":" << state.rejected_generations
               << ",\"antiAliasing\":" << static_cast<unsigned>(presenter.profile().temporal.effective_method) << "}\n";
        first_frame_written_ = true;
        return report ? std::string{} : "Cannot write material capture status";
    }
    if (geometry_pixels < 32) return "Packaged capture contains no visible scene geometry";
    if (capture_id_ == 1)
        initial_resources_ = resources;
    else if (!(features_ && capture_id_ > 15) && initial_resources_.enabled &&
             (resources.active_instances != initial_resources_.active_instances ||
              resources.material_table_entries != initial_resources_.material_table_entries ||
              resources.texture_table_entries != initial_resources_.texture_table_entries ||
              resources.geometry_table_entries != initial_resources_.geometry_table_entries))
        return "Packaged scene restart changed the resident resource counts";

    auto* runtime = session.runtime();
    if (capture_id_ > 15 && script_paused_ && (!runtime->paused() || runtime->current_tick().id.value != script_tick_))
        return "Simulation advanced while the scripted pause menu was open";
    if (capture_id_ > 15 && script_paused_) ++script_paused_frames_;
    const auto old_id = session.scenes().front().world;
    auto* world = runtime->worlds().find(old_id);
    if (!world || runtime->worlds().size() != 1) return "Scene smoke lost its active world";
    ecs::entity observed{};
    for (const auto entity : world->entities().entities())
    {
        const auto* persistent = world->entities().try_get<ecs::persistent_id_component>(entity);
        if (persistent && persistent->value == observed_entity_) observed = entity;
    }
    auto* transform = world->entities().try_get<scene::transform_component>(observed);
    if (!transform) return "Scene smoke lost the observed mesh transform";
    const render::render_object_id object{observed.index, observed.generation};
    const auto mapping = std::find_if(captured.objects.begin(), captured.objects.end(),
                                      [object](const auto& value) { return value.object == object; });
    if (mapping == captured.objects.end()) return "Observed mesh is absent from the frame capture";
    std::size_t observed_pixels{};
    std::uint64_t sum_x{}, sum_y{};
    std::uint32_t min_x = objects->width, min_y = objects->height, max_x{}, max_y{};
    std::array<bool, 64> colors{};
    for (std::size_t offset = 0; offset < objects->data.size(); offset += 4)
    {
        std::uint32_t id{};
        std::memcpy(&id, objects->data.data() + offset, sizeof(id));
        if (id != mapping->encoded_id) continue;
        ++observed_pixels;
        const auto x = static_cast<std::uint32_t>((offset / 4) % objects->width);
        const auto y = static_cast<std::uint32_t>((offset / 4) / objects->width);
        sum_x += x;
        sum_y += y;
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
        if (color->width == objects->width && color->height == objects->height)
        {
            const auto a = std::to_integer<unsigned>(color->data[offset]) / 64;
            const auto b = std::to_integer<unsigned>(color->data[offset + 1]) / 64;
            const auto c = std::to_integer<unsigned>(color->data[offset + 2]) / 64;
            colors[a * 16 + b * 4 + c] = true;
        }
    }
    if (observed_pixels < 32) return "Observed mesh has no visible geometry";
    if (imported_instance_ && std::count(colors.begin(), colors.end(), true) < 2)
        return "Imported material instance has no visible color variation";
    // Imported fixture meshes are centered on their entity origin. Compare the
    // public unjittered projection with actual GPU object-ID coverage, including resize.
    if (imported_instance_)
    {
        const auto camera_entity = scene::find_active_camera(world->entities());
        const auto* camera = world->entities().try_get<scene::camera_component>(camera_entity);
        const auto* pose = world->entities().try_get<scene::transform_component>(camera_entity);
        scene::camera_view view;
        scene::projected_point projected;
        if (!camera || !pose ||
            !scene::make_camera_view(
                *camera, *pose,
                {.width = static_cast<float>(objects->width), .height = static_cast<float>(objects->height)}, view) ||
            !scene::world_to_screen(view, scene::world_position(*transform), projected) || !projected.inside ||
            projected.screen[0] < static_cast<float>(min_x) - 2 ||
            projected.screen[0] > static_cast<float>(max_x) + 2 ||
            projected.screen[1] < static_cast<float>(min_y) - 2 || projected.screen[1] > static_cast<float>(max_y) + 2)
            return "Public camera projection does not match captured object pixels";
    }
    if (capture_id_ == 1)
    {
        if (captured.frame_index != 1) return "Scene smoke missed the first presented frame";
        std::ofstream report(directory_ / "first-frame.json");
        report << "{\"frameIndex\":" << captured.frame_index << ",\"geometryPixels\":" << observed_pixels
               << ",\"centroid\":[" << static_cast<double>(sum_x) / observed_pixels << ','
               << static_cast<double>(sum_y) / observed_pixels << "],\"position\":[" << transform->position[0] << ','
               << transform->position[1] << ',' << transform->position[2]
               << "],\"importedMaterialInstanceVerified\":" << (imported_instance_ ? "true" : "false") << "}\n";
        report.close();
        if (!report) return "Cannot write first-frame evidence";
        first_frame_written_ = true;
        if (first_frame_only_) return {};
    }
    if (capture_id_ == 1)
    {
        // The automated client must keep progressing when another desktop app
        // gains focus. Surface loss/minimization still suspends it below.
        SendMessageW(static_cast<HWND>(native_window), WM_KILLFOCUS, 0, 0);
        if (session.state() != project::packaged_runtime_state::running)
            return "Automated scene smoke suspended after focus loss";
        first_pixels_ = color->data;
        first_objects_ = objects->data;
        transform->position[1] += 1.0f;
        transform->dirty = true;
    }
    else if (capture_id_ == 2)
    {
        if (first_pixels_ == color->data) return "Known transform change did not change the rendered image";
        if (first_objects_.size() != objects->data.size()) return "Movement capture changed object-ID extent";
        std::size_t changed{};
        for (std::size_t offset = 0; offset < first_objects_.size(); offset += 4)
            if (std::memcmp(first_objects_.data() + offset, objects->data.data() + offset, 4) != 0) ++changed;
        if (changed < 32) return "Known transform change did not move visible geometry";
    }
    if (capture_id_ >= 2 && restarts_ < 12)
    {
        auto restarted = session.restart_scene(old_id);
        if (!restarted) return restarted.error().message;
        if (runtime != session.runtime() || runtime->worlds().find(old_id) || runtime->worlds().size() != 1 ||
            restarted.value() == old_id)
            return "Scene restart did not replace exactly one world in the same runtime";
        ++restarts_;
    }
    else if (capture_id_ == 14)
    {
        auto window = static_cast<HWND>(native_window);
        ShowWindow(window, SW_MINIMIZE);
        if (session.state() != project::packaged_runtime_state::suspended)
            return "Minimized packaged surface did not suspend the session";
        ShowWindow(window, SW_RESTORE);
        RECT rectangle{0, 0, 960, 540};
        if (!AdjustWindowRectEx(&rectangle, static_cast<DWORD>(GetWindowLongPtrW(window, GWL_STYLE)), FALSE,
                                static_cast<DWORD>(GetWindowLongPtrW(window, GWL_EXSTYLE))) ||
            !SetWindowPos(window, nullptr, 0, 0, rectangle.right - rectangle.left, rectangle.bottom - rectangle.top,
                          SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE))
            return "Cannot resize packaged smoke window";
    }
    else if (capture_id_ == 15)
    {
        if (color->width != 960 || color->height != 540) return "Restored capture has a stale viewport extent";
        std::ofstream report(directory_ / "result.json");
        report << "{\"renderedFramesVerified\":true,\"sceneRestarts\":" << restarts_
               << ",\"transformChangedPixels\":true,\"backgroundFocusLossVerified\":true"
               << ",\"resizeMinimizeRestoreVerified\":true,\"geometryPixels\":" << geometry_pixels
               << ",\"importedMaterialInstanceVerified\":" << (imported_instance_ ? "true" : "false")
               << ",\"cameraProjectionVerified\":" << (imported_instance_ ? "true" : "false")
               << ",\"resourceCountsVerified\":" << (initial_resources_.enabled ? "true" : "false")
               << ",\"materialCount\":" << resources.material_table_entries
               << ",\"textureCount\":" << resources.texture_table_entries
               << ",\"geometryCount\":" << resources.geometry_table_entries << "}\n";
        report.close();
        if (!report) return "Cannot write packaged smoke result";
        if (!input_script_.is_open())
        {
            finished_ = true;
            return {};
        }
    }
    // Optional generic acceptance input, supplied outside the package. Each
    // capture boundary observes real Win32 messages through the ordinary host
    // router; project code alone interprets widgets and world actions.
    if (capture_id_ >= 15 && input_script_.is_open())
    {
        std::string line;
        bool capture_next{};
        const auto window = static_cast<HWND>(native_window);
        const auto pointer = [&](UINT message, int x, int y)
        { SendMessageW(window, message, message == WM_LBUTTONDOWN ? MK_LBUTTON : 0, MAKELPARAM(x, y)); };
        while (std::getline(input_script_, line))
        {
            if (++script_commands_ > 512) return "Packaged input script exceeds command limit";
            std::istringstream command(line);
            std::string operation;
            command >> operation;
            if (operation.empty()) continue;
            int x{}, y{};
            if (operation == "capture")
            {
                capture_next = true;
                break;
            }
            if (operation == "wait")
            {
                if (!(command >> x) || x < 1 || x > 600) return "Invalid scripted frame wait";
                wait_frames_ = static_cast<std::uint32_t>(x);
                capture_next = true;
                break;
            }
            if (operation == "finish")
            {
                finished_ = true;
                std::ofstream report(directory_ / "input-result.json");
                report << "{\"inputFrames\":" << capture_id_ - 15
                       << ",\"pausedFramesVerified\":" << script_paused_frames_ << "}\n";
                return report ? std::string{} : "Cannot write scripted input result";
            }
            if (operation == "click_observed")
            {
                x = static_cast<int>(sum_x / observed_pixels);
                y = static_cast<int>(sum_y / observed_pixels);
                pointer(WM_LBUTTONDOWN, x, y);
                pointer(WM_LBUTTONUP, x, y);
            }
            else if (operation == "click" || operation == "down" || operation == "up" || operation == "move")
            {
                if (!(command >> x >> y) || x < -32768 || x > 32767 || y < -32768 || y > 32767)
                    return "Invalid scripted pointer coordinates";
                if (operation == "click" || operation == "down") pointer(WM_LBUTTONDOWN, x, y);
                if (operation == "click" || operation == "up") pointer(WM_LBUTTONUP, x, y);
                if (operation == "move") pointer(WM_MOUSEMOVE, x, y);
            }
            else if (operation == "key_down" || operation == "key_up")
            {
                if (!(command >> x) || x < 0 || x > 255) return "Invalid scripted key";
                SendMessageW(window, operation == "key_down" ? WM_KEYDOWN : WM_KEYUP, static_cast<WPARAM>(x), 0);
            }
            else if (operation == "focus")
            {
                if (!(command >> x) || (x != 0 && x != 1)) return "Invalid scripted focus state";
                SendMessageW(window, x ? WM_SETFOCUS : WM_KILLFOCUS, 0, 0);
            }
            else if (operation == "check_pause")
            {
                if (!(command >> x) || (x != 0 && x != 1) || runtime->paused() != (x != 0))
                    return "Scripted pause state does not match runtime";
            }
            else if (operation == "restart")
            {
                auto restarted = session.restart_scene(old_id);
                if (!restarted) return restarted.error().message;
            }
            else if (operation == "check_capture")
            {
                if (!(command >> x) || (x != 0 && x != 1) || (GetCapture() == window) != (x != 0))
                    return "Scripted pointer capture does not match host";
            }
            else if (operation == "cancel_capture")
                ReleaseCapture();
            else if (operation == "resize")
            {
                if (!(command >> x >> y) || x < 320 || x > 3840 || y < 240 || y > 2160)
                    return "Invalid scripted resize extent";
                RECT rectangle{0, 0, x, y};
                if (!AdjustWindowRectEx(&rectangle, static_cast<DWORD>(GetWindowLongPtrW(window, GWL_STYLE)), FALSE,
                                        static_cast<DWORD>(GetWindowLongPtrW(window, GWL_EXSTYLE))) ||
                    !SetWindowPos(window, nullptr, 0, 0, rectangle.right - rectangle.left,
                                  rectangle.bottom - rectangle.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE))
                    return "Scripted resize failed";
            }
            else
                return "Unknown packaged input script command: " + operation;
        }
        if (!capture_next) return "Packaged input script requires explicit finish";
        // Guarantee one opportunity for routed fixed input even on a very fast
        // GPU. Paused runtime still performs presentation without a fixed tick.
        if (!features_)
        {
            auto advanced = session.advance(1.0 / 60.0);
            if (!advanced) return advanced.error().message;
        }
        script_paused_ = runtime->paused();
        script_tick_ = runtime->current_tick().id.value;
    }
    ++capture_id_;
    frames_ = 0;
    if (wait_frames_ == 0) presenter.request_capture(capture_id_);
    return {};
}
} // namespace arc::platform::windows
