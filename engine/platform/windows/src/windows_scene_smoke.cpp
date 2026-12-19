#include "windows_scene_smoke.h"

#include <arc/scene/components.h>
#include <arc/scene/hierarchy.h>

#include <windows.h>

#include <algorithm>
#include <cstring>
#include <fstream>

namespace arc::platform::windows
{
std::string windows_scene_smoke::start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
{
    if (session.scenes().size() != 1) return "Scene smoke requires one startup scene";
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
    presenter.request_capture(capture_id_);
    return {};
}

std::string windows_scene_smoke::after_present(void* native_window, windows_vulkan_presenter& presenter,
                                               project::packaged_runtime_session& session)
{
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
        objects->format != render::render_capture_format::r32_uint || objects->data.size() % 4 != 0)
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
    if (geometry_pixels < 32) return "Packaged capture contains no visible scene geometry";
    if (capture_id_ == 1)
        initial_resources_ = resources;
    else if (initial_resources_.enabled &&
             (resources.active_instances != initial_resources_.active_instances ||
              resources.material_table_entries != initial_resources_.material_table_entries ||
              resources.texture_table_entries != initial_resources_.texture_table_entries ||
              resources.geometry_table_entries != initial_resources_.geometry_table_entries))
        return "Packaged scene restart changed the resident resource counts";

    auto* runtime = session.runtime();
    const auto old_id = session.scenes().front().world;
    auto* world = runtime->worlds().find(old_id);
    if (!world || runtime->worlds().size() != 1) return "Scene smoke lost its active world";
    if (capture_id_ == 1)
    {
        // The automated client must keep progressing when another desktop app
        // gains focus. Surface loss/minimization still suspends it below.
        SendMessageW(static_cast<HWND>(native_window), WM_KILLFOCUS, 0, 0);
        if (session.state() != project::packaged_runtime_state::running)
            return "Automated scene smoke suspended after focus loss";
        first_pixels_ = color->data;
        first_objects_ = objects->data;
        bool moved{};
        for (const auto entity : world->entities().entities())
            if (world->entities().has<scene::mesh_renderer_component>(entity))
            {
                auto* transform = world->entities().try_get<scene::transform_component>(entity);
                if (!transform) continue;
                transform->position[1] += 1.0f;
                transform->dirty = true;
                moved = true;
                break;
            }
        if (!moved) return "Scene smoke has no movable mesh";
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
               << ",\"resourceCountsVerified\":" << (initial_resources_.enabled ? "true" : "false")
               << ",\"materialCount\":" << resources.material_table_entries
               << ",\"textureCount\":" << resources.texture_table_entries
               << ",\"geometryCount\":" << resources.geometry_table_entries << "}\n";
        report.close();
        if (!report) return "Cannot write packaged smoke result";
        finished_ = true;
        return {};
    }
    ++capture_id_;
    frames_ = 0;
    presenter.request_capture(capture_id_);
    return {};
}
} // namespace arc::platform::windows
