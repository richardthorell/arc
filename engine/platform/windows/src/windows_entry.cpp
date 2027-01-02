#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "windows_controller_manager.h"
#include "windows_input_backend.h"

#include <arc/framework/framework.h>
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
#include <arc/platform/windows/packaged_client.h>
#include "windows_vulkan_presenter.h"
#include "windows_scene_smoke.h"
#include "windows_offline_qa.h"
#include "windows_benchmark.h"
#include "windows_offline_qa_input.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <system_error>
#include <utility>
#endif
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
#include <arc/network/live_play_dev_client.h>
#include "windows_live_play_edits.h"
#include "windows_live_play_inspection.h"
#include <atomic>
#include <thread>
#endif

#include <windows.h>
#include <windowsx.h>
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
#include <shellapi.h>
#endif

#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace
{

struct window_state
{
    arc::framework::runtime* runtime{};
    arc::platform::windows::windows_input_backend* input{};
    arc::platform::windows::windows_controller_manager* controllers{};
    std::uint32_t captured_buttons{};
    bool relative_mouse{};
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    arc::project::packaged_runtime_session* session{};
    std::string failure;
    bool pause_on_focus_loss{true};
    arc::platform::windows::offline_qa_input_gate qa_input;
#endif
};

std::wstring widen(const std::string& value)
{
    if (value.empty()) return L"ARC Application";

    const int required =
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), nullptr, 0);

    if (required <= 0) return std::wstring(value.begin(), value.end());

    std::wstring result(static_cast<std::size_t>(required), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), result.data(),
                        required);
    return result;
}

arc::framework::mouse_button translate_mouse_button(UINT message, WPARAM wparam)
{
    switch (message)
    {
        case WM_LBUTTONDOWN:
        case WM_LBUTTONUP:
            return arc::framework::mouse_button::left;
        case WM_RBUTTONDOWN:
        case WM_RBUTTONUP:
            return arc::framework::mouse_button::right;
        case WM_MBUTTONDOWN:
        case WM_MBUTTONUP:
            return arc::framework::mouse_button::middle;
        case WM_XBUTTONDOWN:
        case WM_XBUTTONUP:
            return HIWORD(wparam) == XBUTTON1 ? arc::framework::mouse_button::x1 : arc::framework::mouse_button::x2;
        default:
            return arc::framework::mouse_button::unknown;
    }
}

window_state* state_from_window(HWND window)
{
    return reinterpret_cast<window_state*>(GetWindowLongPtrW(window, GWLP_USERDATA));
}

void release_relative_mouse(window_state* state)
{
    if (!state || !state->relative_mouse) return;
    state->relative_mouse = false;
    ClipCursor(nullptr);
    ShowCursor(TRUE);
}

bool capture_relative_mouse(HWND window, window_state& state)
{
    if (state.relative_mouse) return true;
    RECT area{};
    if (!GetClientRect(window, &area) || area.right <= 0 || area.bottom <= 0) return false;
    POINT corners[2]{{area.left, area.top}, {area.right, area.bottom}};
    if (!ClientToScreen(window, &corners[0]) || !ClientToScreen(window, &corners[1])) return false;
    area = {corners[0].x, corners[0].y, corners[1].x, corners[1].y};
    if (!ClipCursor(&area)) return false;
    ShowCursor(FALSE);
    state.relative_mouse = true;
    return true;
}

#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
void record_status(window_state* state, arc::project::project_status status)
{
    if (state && !status)
    {
        state->failure = status.error().field + ": " + status.error().message;
        state->session->request_stop();
    }
}
#endif

void forward_event(window_state* state, const arc::framework::event& event)
{
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    if (state && state->session)
    {
        record_status(state, state->session->dispatch(event));
        return;
    }
#endif
    if (state && state->runtime) state->runtime->dispatch(event);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam)
{
    if (message == WM_NCCREATE)
    {
        const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
        auto* created = static_cast<window_state*>(create->lpCreateParams);
        if (created && !created->qa_input.attach(window)) return FALSE;
#endif
    }

    window_state* state = state_from_window(window);
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    if (state && !state->qa_input.route(message, wparam, lparam))
        // Foreground raw input still needs Win32's handle cleanup, but must
        // never reach either physical input backend or framework dispatch.
        return message == WM_INPUT ? DefWindowProcW(window, message, wparam, lparam) : 0;
    if (state && message == WM_NCDESTROY) state->qa_input.detach(window);
    if (state && state->session && !state->session->runtime())
    {
        state->runtime = nullptr;
        state->input = nullptr;
        state->controllers = nullptr;
    }
#endif
    if (state && state->input) state->input->process_message(message, wparam, lparam);
    if (state && state->controllers) state->controllers->process_message(message, wparam, lparam);
    arc::framework::runtime* runtime = state ? state->runtime : nullptr;

    switch (message)
    {
        case WM_CLOSE:
            if (runtime)
            {
                arc::framework::event event{};
                event.type = arc::framework::event_type::close_requested;
                forward_event(state, event);
            }
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
            if (state && state->session) state->session->request_stop();
#endif
            DestroyWindow(window);
            return 0;

        case WM_DESTROY:
            release_relative_mouse(state);
            PostQuitMessage(0);
            return 0;

        case WM_SIZE:
            release_relative_mouse(state);
            if (runtime)
            {
                arc::framework::event event{};
                event.type = arc::framework::event_type::resized;
                event.width = static_cast<std::uint32_t>(LOWORD(lparam));
                event.height = static_cast<std::uint32_t>(HIWORD(lparam));
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
                if (state && state->session)
                    record_status(state, event.width && event.height
                                             ? state->session->surface_ready(event.width, event.height)
                                             : state->session->surface_lost());
                else
#endif
                    forward_event(state, event);
            }
            return 0;

        case WM_DPICHANGED:
        {
            const auto* suggested = reinterpret_cast<const RECT*>(lparam);
            if (suggested)
            {
                SetWindowPos(window, nullptr, suggested->left, suggested->top, suggested->right - suggested->left,
                             suggested->bottom - suggested->top, SWP_NOACTIVATE | SWP_NOZORDER);
            }
            return 0;
        }

        case WM_MOVE:
            release_relative_mouse(state);
            return DefWindowProcW(window, message, wparam, lparam);

        case WM_SETFOCUS:
        case WM_KILLFOCUS:
            if (runtime)
            {
                if (message == WM_KILLFOCUS)
                {
                    release_relative_mouse(state);
                    state->captured_buttons = 0;
                    if (GetCapture() == window) ReleaseCapture();
                }
                arc::framework::event event{};
                event.type = message == WM_SETFOCUS ? arc::framework::event_type::focus_gained
                                                    : arc::framework::event_type::focus_lost;
                forward_event(state, event);
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
                if (state && state->session && state->pause_on_focus_loss &&
                    (state->session->state() == arc::project::packaged_runtime_state::running ||
                     state->session->state() == arc::project::packaged_runtime_state::suspended))
                    record_status(state, message == WM_SETFOCUS ? state->session->resume() : state->session->pause());
#endif
            }
            return 0;

        case WM_KEYDOWN:
        case WM_SYSKEYDOWN:
        case WM_KEYUP:
        case WM_SYSKEYUP:
            if (runtime)
            {
                if ((message == WM_KEYDOWN || message == WM_SYSKEYDOWN) && wparam == VK_ESCAPE)
                    release_relative_mouse(state);
                arc::framework::event event{};
                event.type = (message == WM_KEYDOWN || message == WM_SYSKEYDOWN) ? arc::framework::event_type::key_down
                                                                                 : arc::framework::event_type::key_up;
                event.key_code = static_cast<int>(wparam);
                event.repeat = (lparam & (1 << 30)) != 0;
                forward_event(state, event);
            }
            return 0;

        case WM_MOUSEMOVE:
            if (runtime && !state->relative_mouse)
            {
                arc::framework::event event{};
                event.type = arc::framework::event_type::mouse_moved;
                event.x = GET_X_LPARAM(lparam);
                event.y = GET_Y_LPARAM(lparam);
                forward_event(state, event);
            }
            return 0;

        case WM_INPUT:
            if (runtime && state->relative_mouse)
            {
                RAWINPUT raw{};
                UINT size = sizeof(raw);
                const auto bytes = GetRawInputData(reinterpret_cast<HRAWINPUT>(lparam), RID_INPUT, &raw, &size,
                                                   sizeof(RAWINPUTHEADER));
                if (bytes != static_cast<UINT>(-1) && bytes >= sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE) &&
                    raw.header.dwType == RIM_TYPEMOUSE && !(raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE))
                    forward_event(state, {.type = arc::framework::event_type::mouse_relative,
                                          .x = raw.data.mouse.lLastX,
                                          .y = raw.data.mouse.lLastY});
            }
            // DefWindowProc releases the foreground raw-input handle.
            return DefWindowProcW(window, message, wparam, lparam);

        case WM_CANCELMODE:
            release_relative_mouse(state);
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
            if (runtime && state->qa_input.enabled() && state->captured_buttons != 0)
            {
                // Scripted cancellation must not depend on desktop capture:
                // its resulting untagged WM_CAPTURECHANGED is isolated too.
                state->captured_buttons = 0;
                forward_event(state, {.type = arc::framework::event_type::pointer_capture_lost});
            }
#endif
            if (GetCapture() == window) ReleaseCapture();
            return 0;

        case WM_CAPTURECHANGED:
            if (runtime && state->captured_buttons != 0)
            {
                state->captured_buttons = 0;
                forward_event(state, {.type = arc::framework::event_type::pointer_capture_lost});
            }
            return 0;

        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
        case WM_XBUTTONDOWN:
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_MBUTTONUP:
        case WM_XBUTTONUP:
            if (runtime)
            {
                arc::framework::event event{};
                event.type = (message == WM_LBUTTONDOWN || message == WM_RBUTTONDOWN || message == WM_MBUTTONDOWN ||
                              message == WM_XBUTTONDOWN)
                                 ? arc::framework::event_type::mouse_button_down
                                 : arc::framework::event_type::mouse_button_up;
                event.button = translate_mouse_button(message, wparam);
                event.x = GET_X_LPARAM(lparam);
                event.y = GET_Y_LPARAM(lparam);
                const auto button_mask = 1u << static_cast<unsigned>(event.button);
                if (event.type == arc::framework::event_type::mouse_button_down)
                {
                    if (runtime->config().relative_mouse && capture_relative_mouse(window, *state))
                        forward_event(state, {.type = arc::framework::event_type::focus_gained});
                    state->captured_buttons |= button_mask;
                    if (GetCapture() != window) SetCapture(window);
                }
                else
                    state->captured_buttons &= ~button_mask;
                forward_event(state, event);
                if (state->captured_buttons == 0 && GetCapture() == window) ReleaseCapture();
            }
            return 0;

        case WM_MOUSEWHEEL:
            if (runtime)
            {
                arc::framework::event event{};
                event.type = arc::framework::event_type::mouse_wheel;
                event.wheel_delta =
                    static_cast<float>(GET_WHEEL_DELTA_WPARAM(wparam)) / static_cast<float>(WHEEL_DELTA);
                POINT pointer{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
                if (!ScreenToClient(window, &pointer)) return 0;
                event.x = pointer.x;
                event.y = pointer.y;
                forward_event(state, event);
            }
            return 0;

        default:
            return DefWindowProcW(window, message, wparam, lparam);
    }
}

DWORD window_style(const arc::framework::application_config& config)
{
    if (config.resizable) return WS_OVERLAPPEDWINDOW;

    return WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
}

arc::framework::platform_capabilities query_platform_capabilities() noexcept
{
    SYSTEM_INFO system{};
    GetNativeSystemInfo(&system);
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    const bool memory_available = GlobalMemoryStatusEx(&memory) == TRUE;
    return {.family = arc::framework::platform_family::windows,
            .form_factor = arc::framework::device_form_factor::desktop,
            .logical_processor_count = system.dwNumberOfProcessors,
            .system_memory_bytes = memory_available ? memory.ullTotalPhys : 0u,
            .window_system = true,
            .high_dpi = true,
            .multiple_windows = true,
            .dynamic_libraries = true,
            .persistent_local_storage = true,
            .native_package_assets = false};
}

#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
std::filesystem::path executable_path()
{
    std::wstring buffer(512, L'\0');
    for (;;)
    {
        const DWORD size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (!size || size >= 32768) return {};
        if (size < buffer.size())
        {
            buffer.resize(size);
            return std::filesystem::path(buffer);
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::filesystem::path writable_data_root(const std::string& project_guid)
{
    const DWORD required = GetEnvironmentVariableW(L"LOCALAPPDATA", nullptr, 0);
    if (required <= 1) return {};
    std::wstring value(required, L'\0');
    const DWORD size = GetEnvironmentVariableW(L"LOCALAPPDATA", value.data(), required);
    if (!size || size >= required) return {};
    value.resize(size);
    return std::filesystem::path(value) / L"ARC" / widen(project_guid);
}

// Extract Unicode process arguments using the Windows parser; do not split
// WinMain's LPSTR at whitespace (it would corrupt quoted paths and values).
// No raw argv or invalid endpoint is ever included in an error diagnostic.
arc::core::result<std::vector<std::string>, arc::project::project_error> arguments_from_windows_command_line()
{
    namespace project = arc::project;
    int count = 0;
    auto* arguments = CommandLineToArgvW(GetCommandLineW(), &count);
    if (!arguments)
        return arc::core::result<std::vector<std::string>, project::project_error>::failure(
            {.code = project::project_error_code::invalid_descriptor,
             .field = "content",
             .message = "Unable to parse Windows launch arguments"});
    std::vector<std::string> owned;
    bool valid = true;
    for (int index = 1; index < count; ++index)
    {
        const int length =
            WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arguments[index], -1, nullptr, 0, nullptr, nullptr);
        if (length <= 0)
        {
            valid = false;
            break;
        }
        std::string utf8(static_cast<std::size_t>(length), '\0');
        if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arguments[index], -1, utf8.data(), length, nullptr,
                                nullptr) != length)
        {
            valid = false;
            break;
        }
        utf8.resize(static_cast<std::size_t>(length - 1));
        owned.push_back(std::move(utf8));
    }
    LocalFree(arguments);
    if (!valid)
        return arc::core::result<std::vector<std::string>, project::project_error>::failure(
            {.code = project::project_error_code::invalid_descriptor,
             .field = "content",
             .message = "Invalid Unicode launch argument"});
    return arc::core::result<std::vector<std::string>, project::project_error>::success(std::move(owned));
}

// GUI-subsystem applications do not necessarily have stdout/stderr. Write a
// deterministic CI-only diagnostic file rather than displaying modal UI.
bool write_ci_smoke_diagnostic(std::string_view text)
{
    const DWORD length = GetEnvironmentVariableW(L"ARC_CI_SMOKE_LOG", nullptr, 0);
    if (length <= 1 || length > 32768) return false;
    std::wstring path(length, L'\0');
    const DWORD actual = GetEnvironmentVariableW(L"ARC_CI_SMOKE_LOG", path.data(), length);
    if (actual == 0 || actual >= length) return false;
    path.resize(actual);
    std::ofstream out(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << text << '\n';
    out.flush();
    return out.good();
}

int boot_failure(const std::string& message)
{
    const auto wide = widen(message);
    OutputDebugStringW(wide.c_str());
    if (!write_ci_smoke_diagnostic("failure: " + message))
        MessageBoxW(nullptr, wide.c_str(), L"ARC packaged client failure", MB_OK | MB_ICONERROR);
    return -5;
}
#endif

} // namespace

int WINAPI WinMain(HINSTANCE instance, HINSTANCE, LPSTR command_line, int show_command)
{
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

#if !defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    (void)command_line;
#endif

#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    namespace fs = std::filesystem;
    namespace project = arc::project;
    const auto launch_began = std::chrono::steady_clock::now();
    const std::string_view packaged_arguments = command_line ? std::string_view(command_line) : std::string_view{};
    const bool scene_smoke = packaged_arguments.find("--ci-scene-smoke") != std::string_view::npos;
    const bool offline_qa = arc::platform::windows::windows_offline_qa::requested();
    const bool first_frame_smoke = packaged_arguments.find("--ci-first-frame-smoke") != std::string_view::npos;
    const bool render_smoke =
        scene_smoke || first_frame_smoke || packaged_arguments.find("--ci-render-smoke") != std::string_view::npos;
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    namespace live = arc::network::live_play_dev;
    auto handoff_pipe = GetStdHandle(STD_INPUT_HANDLE);
    if (!handoff_pipe || handoff_pipe == INVALID_HANDLE_VALUE || GetFileType(handoff_pipe) != FILE_TYPE_PIPE)
        return boot_failure("Development Live Play requires a protected inherited stdin pipe");
    live::launch_handoff handoff;
    std::string connection_error;
    const bool received =
        live::read_launch_handoff(reinterpret_cast<std::uintptr_t>(handoff_pipe), handoff, connection_error);
    CloseHandle(handoff_pipe);
    if (!received) return boot_failure(connection_error);
    // C9 first-scene acquisition may take longer than the editor control
    // socket's idle timeout. Connect only AFTER verified package startup,
    // so the first authenticated heartbeat never stalls behind asset IO.
    auto live_client = std::make_unique<live::client>();
#endif
    auto definition = arc::platform::windows::configure_packaged_client();
    const fs::path executable = executable_path();
    const fs::path storage = writable_data_root(definition.expected.project_guid);
    if (!executable.is_absolute() || !storage.is_absolute())
        return boot_failure("Cannot resolve the native executable or per-user application storage");

    std::error_code storage_error;
    fs::create_directories(storage, storage_error);
    if (storage_error) return boot_failure("Cannot create writable application storage: " + storage_error.message());

    arc::jobs::job_system jobs{
        {.worker_count = 1, .run_inline = false, .io_worker_count = 2, .enable_render_thread = false}};
    arc::io::async_file_service native_files{jobs};
    arc::io::virtual_file_system files{jobs};
    const auto arguments = arguments_from_windows_command_line();
    if (!arguments) return boot_failure(arguments.error().message);
    std::vector<std::string_view> argument_views;
    for (const auto& argument : arguments.value())
        argument_views.emplace_back(argument);
    const auto content_options = project::parse_runtime_content_arguments(argument_views);
    if (!content_options) return boot_failure(content_options.error().field + ": " + content_options.error().message);
    const auto benchmark_options = project::parse_runtime_benchmark_arguments(argument_views);
    if (!benchmark_options) return boot_failure(benchmark_options.error().message);
    const bool benchmark = benchmark_options.value().has_value();
    if (benchmark && (render_smoke || offline_qa))
        return boot_failure("Benchmark and smoke/QA modes require separate runs");
    if (benchmark)
    {
        definition.config.initial_width = benchmark_options.value()->width;
        definition.config.initial_height = benchmark_options.value()->height;
        definition.config.relative_mouse = false;
    }

    project::runtime_boot_request boot;
    boot.content.trusted_launch = content_options.value();
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    if (handoff.content)
    {
        if (content_options.value().server || content_options.value().mode)
            return boot_failure("Attached Development Play cannot override private C9 pairing through argv");
        boot.content.trusted_launch.server = handoff.content->origin;
        boot.content.trusted_launch.mode = project::runtime_content_mode::remote;
    }
#endif
    boot.role = project::runtime_launch_role::client;
    boot.host.distribution.kind = project::runtime_distribution_location_kind::executable;
    boot.host.distribution.native_path = executable;
    boot.host.writable_storage_root = storage;
    boot.host.capabilities = query_platform_capabilities();
    boot.host.benchmark = benchmark_options.value();
    boot.expected = std::move(definition.expected);
    project::packaged_runtime_request request{.boot = std::move(boot),
                                              .files = files,
                                              .native_files = &native_files,
                                              .registrations = std::move(definition.registrations),
                                              .config = std::move(definition.config)};
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    if (handoff.content)
    {
        request.content_jobs = &jobs;
        request.content_pairing =
            project::packaged_remote_content_pairing{.base_build_id = handoff.build_id,
                                                     .token = handoff.content->token,
                                                     .scene_asset_guid = handoff.content->scene_asset_guid,
                                                     .descriptor_sha256 = handoff.content->descriptor_sha256,
                                                     .texture_family = handoff.content->texture_family,
                                                     .generation = handoff.content->generation};
    }
#endif
    static_cast<void>(write_ci_smoke_diagnostic("starting packaged runtime bootstrap"));
    auto started = project::start_packaged_runtime(std::move(request));
    if (!started) return boot_failure(started.error().field + ": " + started.error().message);
    auto session = std::move(started).value();
    if (render_smoke) static_cast<void>(write_ci_smoke_diagnostic("packaged runtime started"));
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    if (!live_client->connect(handoff, connection_error)) return boot_failure(connection_error);
    if (!live_client->send_state("starting", 0, 0, connection_error)) return boot_failure(connection_error);
    const bool live_remote_scene_ready =
        handoff.content && session->active_remote_generation() == handoff.content->generation;
    // The network worker owns the client; socket timeouts cannot stall rendering,
    // input dispatch, scene simulation or the editor's Authoring World.
    std::atomic<std::uint64_t> live_ticks{0};
    std::atomic<int> live_phase{1}; // running=1, paused=2
    // Editor edits stay disabled until the exact cooked scene and offer
    // identity have been verified; a connected socket is never enough.
    std::atomic<bool> live_baseline_active{false};
    std::atomic<bool> live_force_hierarchy{false};
    live::edit_mailbox live_edits;
    live::inspection_mailbox live_inspections;
    arc::platform::windows::live_play_property_applier live_edit_applier;
    arc::platform::windows::live_play_runtime_inspector live_inspector;
    std::jthread live_worker(
        [client = std::move(live_client), &handoff, live_remote_scene_ready, &live_ticks, &live_phase,
         &live_baseline_active, &live_force_hierarchy, &live_edits, &live_inspections](std::stop_token stop) mutable
        {
            std::string error;
            std::optional<live::hierarchy_snapshot> last_sent_hierarchy;
            int last_phase = 0;
            auto last_heartbeat = std::chrono::steady_clock::now();
            auto reconnect_deadline = std::chrono::steady_clock::time_point{};
            while (!stop.stop_requested())
            {
                if (!client->connected())
                {
                    const auto now = std::chrono::steady_clock::now();
                    if (reconnect_deadline == std::chrono::steady_clock::time_point{})
                    {
                        // Revoke edit authority as soon as the socket is lost,
                        // not only after a new connection is established.
                        live_baseline_active.store(false);
                        live_edits.clear();
                        live_inspections.clear();
                        last_sent_hierarchy.reset();
                        reconnect_deadline = now + std::chrono::seconds(12);
                    }
                    if (now >= reconnect_deadline) break;
                    std::string retry_error;
                    if (!client->reconnect(handoff, retry_error))
                    {
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        continue;
                    }
                    // Reconnected Development transport never reuses stale pending
                    // edit authority or component inspection requests.
                    live_baseline_active.store(false);
                    live_edits.clear();
                    live_inspections.clear();
                    last_sent_hierarchy.reset();
                    live_force_hierarchy.store(true);
                    last_phase = 0;
                    last_heartbeat = now;
                    reconnect_deadline = std::chrono::steady_clock::time_point{};
                }
                error.clear();
                const int phase = live_phase.load();
                if (phase != last_phase)
                {
                    if (!client->send_state(phase == 2 ? "paused" : "running", live_ticks.load(), live_ticks.load(),
                                            error))
                    {
                        client->close();
                        continue;
                    }
                    last_phase = phase;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - last_heartbeat >= std::chrono::seconds(1))
                {
                    if (!client->send_heartbeat(error))
                    {
                        client->close();
                        continue;
                    }
                    last_heartbeat = now;
                }
                // Only this worker writes to the TCP client. Runtime thread
                // results arrive through the bounded mailbox, never via a
                // cross-thread client.send_* or direct ECS socket callback.
                for (const auto& result : live_edits.take_results())
                {
                    const bool sent = result.applied
                                          ? client->send_ack(result.request_id, result.applied_revision, error)
                                          : client->send_rejected_ack(result.request_id, result.code, error);
                    if (!sent) break;
                }
                if (!error.empty())
                {
                    client->close();
                    continue;
                }
                // Snapshot/result serialization stays on the socket owner,
                // never on the world simulation thread.
                if (auto snapshot = live_inspections.take_snapshot())
                {
                    // Coalescing occurs before this point. Diff against the LAST
                    // successfully transmitted state, never the last sampled state.
                    const auto delta =
                        last_sent_hierarchy ? live::diff_hierarchy(*last_sent_hierarchy, *snapshot) : std::nullopt;
                    const bool sent = delta ? client->send_hierarchy_changed(*delta, error)
                                            : client->send_hierarchy_snapshot(*snapshot, error);
                    if (!sent)
                    {
                        client->close();
                        continue;
                    }
                    last_sent_hierarchy = std::move(*snapshot);
                }
                for (const auto& outcome : live_inspections.take_results())
                {
                    const bool sent = outcome.result
                                          ? client->send_inspection_result(*outcome.result, error)
                                          : client->send_rejected_ack(outcome.request_id, outcome.error_code, error);
                    if (!sent) break;
                }
                if (!error.empty())
                {
                    client->close();
                    continue;
                }
                const auto incoming = client->poll(30, error);
                if (!error.empty())
                {
                    client->close();
                    continue;
                }
                if (incoming && incoming->type == "session.resync.request")
                {
                    // Only the runtime frame thread may inspect the ECS. The
                    // socket worker invalidates its delta base and asks the
                    // frame thread for one forced full snapshot.
                    last_sent_hierarchy.reset();
                    static_cast<void>(live_inspections.take_snapshot());
                    live_force_hierarchy.store(true);
                }
                else if (incoming && incoming->type == "scene.baseline.offer")
                {
                    // The network client has already authenticated and fully
                    // validated the v1 message. This gate binds its exact
                    // metadata to the protected launch pairing AND to the
                    // successfully materialized C9 startup scene.
                    const bool matched =
                        live_remote_scene_ready && handoff.content && incoming->baseline &&
                        incoming->baseline->scene_guid == handoff.content->scene_guid &&
                        incoming->baseline->authoring_sha256 == handoff.content->authoring_sha256 &&
                        incoming->baseline->authoring_revision == handoff.content->authoring_revision &&
                        incoming->baseline->cooked_generation == handoff.content->generation &&
                        incoming->baseline->cooked_release_sha256 == handoff.content->descriptor_sha256;
                    live_baseline_active.store(false);
                    if (!client->send_baseline_status(
                            matched ? "active" : "rejected",
                            matched ? "none" : (live_remote_scene_ready ? "incompatible" : "unavailable"), error))
                    {
                        client->close();
                        continue;
                    }
                    live_baseline_active.store(matched);
                }
                else if (incoming && incoming->inspection)
                {
                    if (!live_inspections.enqueue(*incoming->inspection))
                        if (!client->send_rejected_ack(incoming->message_id, "busy", error))
                        {
                            client->close();
                            continue;
                        }
                }
                else if (incoming && incoming->edit)
                {
                    if (!live_baseline_active.load())
                    {
                        if (!client->send_rejected_ack(incoming->message_id, "restart_required", error))
                        {
                            client->close();
                            continue;
                        }
                    }
                    else if (!live_edits.enqueue(*incoming->edit))
                    {
                        if (!client->send_rejected_ack(incoming->message_id, "busy", error)) break;
                    }
                }
            }
            if (client->connected())
                static_cast<void>(client->send_state("stopped", live_ticks.load(), live_ticks.load(), error));
            client->close();
        });
#endif
    // This exercises the real Shipping bootstrap and startup scene on CI
    // without requiring a GPU or opening a window. Normal launches are unchanged.
    if (packaged_arguments.find("--ci-smoke") != std::string_view::npos)
    {
        if (packaged_arguments.find("--ci-smoke-step") != std::string_view::npos)
        {
            auto& smoke_runtime = *session->runtime();
            smoke_runtime.pause();
            if (!smoke_runtime.step(1)) return boot_failure("Cannot schedule CI fixed step");
            const auto frame = smoke_runtime.advance(0.0);
            if (frame.completed_ticks != 1 || !smoke_runtime.running())
                return boot_failure("Packaged client CI fixed step failed");
            for (const auto id : smoke_runtime.worlds().ordered_worlds())
                if (const auto* world = smoke_runtime.worlds().find(id);
                    world && world->state() == arc::framework::runtime_world_state::faulted)
                    return boot_failure("Packaged client CI fixed step failed: " + world->fault_message());
        }
        auto stopped = session->shutdown();
        if (!stopped) return boot_failure(stopped.error().field + ": " + stopped.error().message);
        if (!write_ci_smoke_diagnostic("ARC packaged client bootstrap smoke passed"))
            return boot_failure("Cannot publish CI smoke success diagnostic");
        return 0;
    }
    arc::framework::runtime& runtime = *session->runtime();
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    // L1.4e holds execute after gameplay's fixed steps and before presentation.
    // The host frame thread alone owns the applier and ECS writes.
    runtime.set_before_presentation_hook([&runtime, &live_edit_applier, &live_baseline_active]()
                                         { live_edit_applier.after_simulation(runtime, live_baseline_active.load()); });
#endif
#else
    std::unique_ptr<arc::framework::application> app = arc::framework::create_application();
    if (!app) return -1;

    arc::framework::runtime runtime(*app);
    runtime.set_platform_capabilities(query_platform_capabilities());
#endif
    arc::platform::windows::windows_input_backend input_backend(runtime.input());
    arc::platform::windows::windows_controller_manager controller_manager(runtime.input());
    window_state state{.runtime = &runtime,
                       .input = &input_backend,
                       .controllers = &controller_manager
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
                       ,
                       .session = session.get(),
                       .pause_on_focus_loss = !(scene_smoke || first_frame_smoke || offline_qa || benchmark),
                       .qa_input = arc::platform::windows::offline_qa_input_gate{offline_qa || benchmark}
#endif
    };
    const arc::framework::application_config& config = runtime.config();
    const std::wstring class_name = L"ArcWindowsHost";
    const std::wstring title = widen(config.title);

    WNDCLASSEXW window_class{};
    window_class.cbSize = sizeof(window_class);
    window_class.style = CS_HREDRAW | CS_VREDRAW;
    window_class.lpfnWndProc = window_proc;
    window_class.hInstance = instance;
    window_class.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    window_class.lpszClassName = class_name.c_str();

    if (!RegisterClassExW(&window_class)) return -2;

    RECT rect{};
    rect.right = static_cast<LONG>(config.initial_width);
    rect.bottom = static_cast<LONG>(config.initial_height);
    const DWORD style = window_style(config);
    AdjustWindowRectExForDpi(&rect, style, FALSE, 0, GetDpiForSystem());

    HWND window = CreateWindowExW(0, class_name.c_str(), title.c_str(), style, CW_USEDEFAULT, CW_USEDEFAULT,
                                  rect.right - rect.left, rect.bottom - rect.top, nullptr, nullptr, instance, &state);

    if (!window) return -3;
    if (!input_backend.attach(window))
    {
        DestroyWindow(window);
        return -4;
    }
    static_cast<void>(controller_manager.attach(window));

#if !defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    runtime.start();
#else
    record_status(&state, session->surface_ready(config.initial_width, config.initial_height));
    arc::platform::windows::windows_vulkan_presenter presenter;
    arc::platform::windows::windows_scene_smoke scene_check;
    arc::platform::windows::windows_offline_qa qa_check;
    arc::platform::windows::windows_benchmark benchmark_check;
    if (render_smoke) static_cast<void>(write_ci_smoke_diagnostic("initializing packaged renderer"));
    if (const auto error = presenter.initialize(window, *session); !error.empty())
    {
        DestroyWindow(window);
        static_cast<void>(session->shutdown());
        return boot_failure("Renderer startup failed: " + error);
    }
    if (render_smoke) static_cast<void>(write_ci_smoke_diagnostic("presenting packaged renderer frame"));
    if (benchmark)
    {
        const auto startup_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launch_began).count();
        if (const auto error = benchmark_check.start(presenter, *session, startup_ms); !error.empty())
            return boot_failure(error);
    }
    if (offline_qa)
    {
        const auto error = render_smoke ? std::string("Offline QA requires a separate run from capture smoke")
                                        : qa_check.start(presenter, *session);
        if (!error.empty())
        {
            presenter.shutdown();
            DestroyWindow(window);
            static_cast<void>(session->shutdown());
            return boot_failure(error);
        }
    }
    if (scene_smoke || first_frame_smoke)
        if (const auto error = scene_check.start(presenter, *session, first_frame_smoke); !error.empty())
        {
            presenter.shutdown();
            DestroyWindow(window);
            static_cast<void>(session->shutdown());
            return boot_failure(error);
        }
#endif

    if (config.visible)
    {
        ShowWindow(window, config.maximized ? SW_SHOWMAXIMIZED : show_command);
        UpdateWindow(window);
        if (config.start_focused) SetForegroundWindow(window);
    }

    MSG message{};
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    using clock = std::chrono::steady_clock;
    auto last_frame = clock::now();
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    auto next_inspection_sample = clock::time_point{};
#endif
    while (session->state() == project::packaged_runtime_state::running ||
           session->state() == project::packaged_runtime_state::suspended)
#else
    while (runtime.running())
#endif
    {
        runtime.input().begin_frame();
        controller_manager.poll();
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
        {
            if (message.message == WM_QUIT)
            {
#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
                session->request_stop();
#else
                runtime.request_stop();
#endif
                break;
            }

            TranslateMessage(&message);
            DispatchMessageW(&message);
        }

#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
        if (!session->runtime()) break;
        const auto now = clock::now();
        const double wall_delta = std::chrono::duration<double>(now - last_frame).count();
        const double delta = scene_check.fixed_timestep() || offline_qa ? 1.0 / 60.0 : wall_delta;
        last_frame = now;
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
        // Socket loss and baseline rejection revoke any transform holds
        // before the next frame, including when no new edits arrive.
        if (!live_baseline_active.load()) live_edit_applier.clear();
        // Apply edits on the owning host frame thread, before advancing.
        // Active holds are reconciled again between fixed ticks and render.
        for (const auto& edit : live_edits.take_edits())
        {
            const auto outcome = live_edit_applier.apply(runtime, edit, live_baseline_active.load());
            if (!live_edits.report(outcome))
            {
                state.failure = "Live Play command result mailbox overflow";
                session->request_stop();
                break;
            }
        }
#endif
        if (session->state() == project::packaged_runtime_state::running ||
            session->state() == project::packaged_runtime_state::suspended)
        {
            const auto advance_started = offline_qa || benchmark ? clock::now() : clock::time_point{};
            if (offline_qa) qa_check.before_advance();
            if (benchmark) benchmark_check.before_advance();
            auto frame = session->advance(delta);
            const double advance_milliseconds =
                offline_qa || benchmark
                    ? std::chrono::duration<double, std::milli>(clock::now() - advance_started).count()
                    : 0;
            if (!frame)
            {
                state.failure = frame.error().field + ": " + frame.error().message;
                session->request_stop();
                break;
            }
            else if (session->state() == project::packaged_runtime_state::running)
            {
                RECT client{};
                if (GetClientRect(window, &client))
                {
                    const auto width = static_cast<std::uint32_t>(client.right - client.left);
                    const auto height = static_cast<std::uint32_t>(client.bottom - client.top);
                    if (const auto error = presenter.present(width, height, static_cast<float>(delta)); !error.empty())
                    {
                        state.failure = "Renderer frame failed: " + error;
                        session->request_stop();
                    }
                    else if (benchmark)
                    {
                        if (const auto benchmark_error = benchmark_check.after_present(presenter, advance_milliseconds);
                            !benchmark_error.empty())
                        {
                            state.failure = benchmark_error;
                            session->request_stop();
                        }
                        else if (benchmark_check.auto_exit())
                            session->request_stop();
                    }
                    else if (offline_qa)
                    {
                        if (const auto qa_error =
                                qa_check.after_present(window, presenter, *session, wall_delta, advance_milliseconds,
                                                       frame.value().completed_ticks);
                            !qa_error.empty())
                        {
                            state.failure = qa_error;
                            session->request_stop();
                        }
                        else if (qa_check.finished())
                            session->request_stop();
                    }
                    else if (scene_smoke || first_frame_smoke)
                    {
                        if (const auto smoke_error = scene_check.after_present(window, presenter, *session, wall_delta);
                            !smoke_error.empty())
                        {
                            state.failure = "Scene smoke failed: " + smoke_error;
                            session->request_stop();
                        }
                        else if (scene_check.finished())
                            session->request_stop();
                    }
                    else if (render_smoke)
                    {
                        static_cast<void>(write_ci_smoke_diagnostic("packaged renderer frame presented"));
                        session->request_stop();
                    }
                }
            }
        }
        if (session->state() == project::packaged_runtime_state::suspended) Sleep(8);
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
        live_phase.store(session->state() == project::packaged_runtime_state::suspended ? 2 : 1);
        ++live_ticks;
        // Read-only ECS inspection happens on this same owning frame thread.
        // Its immutable payload is handed to the socket worker through a
        // bounded mailbox. Sample hierarchy at <=4 Hz and only on changes.
        for (const auto& inspection_request : live_inspections.take_requests())
        {
            if (!live_inspections.report(live_inspector.inspect(runtime, inspection_request)))
            {
                state.failure = "Live Play inspection result mailbox overflow";
                session->request_stop();
                break;
            }
        }
        const bool force_hierarchy = live_force_hierarchy.exchange(false);
        if (force_hierarchy || clock::now() >= next_inspection_sample)
        {
            if (auto snapshot = live_inspector.sample(runtime, force_hierarchy))
                live_inspections.publish(std::move(*snapshot));
            next_inspection_sample = clock::now() + std::chrono::milliseconds(250);
        }
#endif
#else
        if (runtime.running()) runtime.tick();
#endif
    }

#if defined(ARC_WINDOWS_PACKAGED_BOOTSTRAP)
    state.runtime = nullptr;
    state.session = nullptr;
    state.input = nullptr;
    state.controllers = nullptr;
    presenter.shutdown();
#if defined(ARC_WINDOWS_LIVE_PLAY_DEV)
    live_baseline_active.store(false);
    live_worker.request_stop();
    live_worker.join();
    if (auto* active_runtime = session->runtime()) active_runtime->set_before_presentation_hook({});
    live_edits.clear();
    live_edit_applier.clear();
    live_inspections.clear();
    live_inspector.reset();
#endif
    auto stopped = session->shutdown();
    if (!stopped && state.failure.empty()) state.failure = stopped.error().field + ": " + stopped.error().message;
    if (offline_qa)
        if (const auto error = qa_check.finish(state.failure); !error.empty() && state.failure.empty())
            state.failure = error;
    if (benchmark)
        if (const auto error = benchmark_check.finish(state.failure); !error.empty() && state.failure.empty())
            state.failure = error;
    if (!state.failure.empty()) return boot_failure(state.failure);
    if (scene_smoke && !scene_check.finished()) return boot_failure("Packaged scene smoke ended before acceptance");
    if (render_smoke && !write_ci_smoke_diagnostic(scene_smoke ? "ARC packaged client scene smoke passed"
                                                               : "ARC packaged client render smoke passed"))
        return boot_failure("Cannot publish CI render smoke success diagnostic");
#else
    runtime.shutdown();
#endif
    return 0;
}
