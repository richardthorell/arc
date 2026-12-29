#include "windows_offline_qa.h"
#include "windows_offline_qa_input.h"

#include <arc/framework/runtime.h>
#include <arc/scene/components.h>
#include <nlohmann/json.hpp>

#include <windows.h>
#include <psapi.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arc::platform::windows
{
namespace
{
using json = nlohmann::json;
using clock = std::chrono::steady_clock;
double milliseconds(clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}
double seconds(clock::duration duration)
{
    return std::chrono::duration<double>(duration).count();
}

std::filesystem::path config_path()
{
    const DWORD required = GetEnvironmentVariableW(L"ARC_OFFLINE_QA_CONFIG", nullptr, 0);
    if (required <= 1 || required > 32768) return {};
    std::wstring text(required, L'\0');
    const DWORD size = GetEnvironmentVariableW(L"ARC_OFFLINE_QA_CONFIG", text.data(), required);
    if (!size || size >= required) return {};
    text.resize(size);
    return text;
}

std::filesystem::path utf8_path(const std::string& text)
{
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::uint32_t integer(const json& document, const char* key, std::uint32_t fallback, std::uint32_t minimum,
                      std::uint32_t maximum)
{
    if (!document.contains(key)) return fallback;
    const auto& value = document.at(key);
    if (!value.is_number_unsigned() && (!value.is_number_integer() || value.get<std::int64_t>() < 0))
        throw std::runtime_error(std::string("Invalid QA integer: ") + key);
    const auto number = value.get<std::uint64_t>();
    if (number < minimum || number > maximum)
        throw std::runtime_error(std::string("QA integer outside limits: ") + key);
    return static_cast<std::uint32_t>(number);
}

framework::runtime_world* active_world(project::packaged_runtime_session& session)
{
    if (!session.runtime() || session.scenes().size() != 1) return nullptr;
    return session.runtime()->worlds().find(session.scenes().front().world);
}

json counters(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
{
    auto* world = active_world(session);
    if (!world) throw std::runtime_error("QA requires one active runtime world");
    if (!world->fault_message().empty()) throw std::runtime_error("QA world fault: " + world->fault_message());
    const auto memory = session.runtime()->memory().snapshot();
    const auto jobs = session.runtime()->jobs().snapshot(false);
    std::uint64_t allocations{}, deallocations{};
    for (const auto& domain : memory.domains)
    {
        allocations += domain.stats.allocation_count;
        deallocations += domain.stats.deallocation_count;
    }
    PROCESS_MEMORY_COUNTERS_EX process{};
    process.cb = static_cast<DWORD>(sizeof(process));
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&process),
                              static_cast<DWORD>(sizeof(process))))
        throw std::runtime_error("Cannot sample QA process memory");
    const auto resources = presenter.resources();
    std::uint64_t visible_meshes{};
    world->entities().view<scene::mesh_renderer_component>().each(
        [&](ecs::entity, const auto& mesh)
        {
            if (mesh.visible && mesh.mesh.valid() && mesh.material.valid()) ++visible_meshes;
        });
    world->entities().view<scene::skinned_mesh_renderer_component>().each(
        [&](ecs::entity, const auto& mesh)
        {
            if (mesh.visible && mesh.mesh.valid() && mesh.material.valid()) ++visible_meshes;
        });
    return {{"world", world->id().value},
            {"activeEntities", world->entities().live_count()},
            {"visibleMeshes", visible_meshes},
            {"trackedBytes", memory.global_bytes_outstanding},
            {"allocations", allocations},
            {"deallocations", deallocations},
            {"workingSetBytes", process.WorkingSetSize},
            {"privateBytes", process.PrivateUsage},
            {"queuedJobs", jobs.queued_general + jobs.queued_main + jobs.queued_render + jobs.queued_io},
            {"jobsSubmitted", jobs.submitted},
            {"jobsCompleted", jobs.completed},
            {"jobsFailed", jobs.failed},
            {"gpuInstances", resources.active_instances},
            {"materials", resources.material_table_entries},
            {"textures", resources.texture_table_entries},
            {"geometry", resources.geometry_table_entries},
            {"skinPalettes", resources.skin_palette_table_entries}};
}

void scripted_input(HWND window, UINT message, WPARAM wparam = 0, LPARAM lparam = 0)
{
    if (!offline_qa_input_gate::send(window, message, wparam, lparam))
        throw std::runtime_error("QA window did not route scripted input");
}

void key(HWND window, int code)
{
    scripted_input(window, WM_KEYDOWN, static_cast<WPARAM>(code));
    scripted_input(window, WM_KEYUP, static_cast<WPARAM>(code));
}
} // namespace

struct windows_offline_qa::implementation
{
    struct advance_timing
    {
        clock::time_point began;
        double fixed_phase_ms{};
    };
    std::shared_ptr<advance_timing> timing{std::make_shared<advance_timing>()};
    json report, configuration, sampled_counters, cycle_start;
    std::filesystem::path output;
    std::ofstream frames, cycle_evidence;
    std::vector<std::string> script;
    std::string stage{"session"};
    std::uint32_t warmup{120}, samples{1200}, cycles{100}, event_interval{120};
    double soak_seconds{1800}, measured_soak_seconds{};
    std::uint64_t frame{}, stage_frame{}, cycle_frame{}, cycle_index{}, sampled_frame{};
    std::size_t command{};
    std::uint32_t wait{};
    bool complete{}, active{}, paused_wait{}, waiting{}, gpu_timestamps{};
    std::uint64_t paused_tick{};
    clock::time_point began, cycle_began, soak_began;

    void begin_cycle(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
    {
        command = 0;
        wait = 0;
        waiting = false;
        cycle_frame = 0;
        sampled_frame = 0;
        cycle_began = clock::now();
        cycle_start = counters(presenter, session);
    }

    std::string restart(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
    {
        auto* world = active_world(session);
        if (!world || session.runtime()->paused()) return "QA cannot restart a paused or missing world";
        const auto previous = world->id();
        const auto next = session.restart_scene(previous);
        if (!next) return next.error().message;
        if (next.value() == previous || session.runtime()->worlds().find(previous) || !active_world(session))
            return "QA restart did not invalidate the previous world";
        begin_cycle(presenter, session);
        return {};
    }

    std::string commands(HWND window, windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
    {
        if (waiting)
        {
            if (paused_wait &&
                (!session.runtime()->paused() || session.runtime()->current_tick().id.value != paused_tick))
                return "QA simulation advanced during a paused input wait";
            if (--wait != 0) return {};
            waiting = false;
        }
        while (command < script.size())
        {
            std::istringstream input(script[command++]);
            std::string operation;
            input >> operation;
            if (operation.empty() || operation.front() == '#') continue;
            int x{}, y{};
            const auto pointer = [&](UINT message)
            { scripted_input(window, message, message == WM_LBUTTONDOWN ? MK_LBUTTON : 0, MAKELPARAM(x, y)); };
            if (operation == "wait")
            {
                if (!(input >> x) || x < 1 || x > 360000) return "Invalid QA frame wait";
                wait = static_cast<std::uint32_t>(x);
                waiting = true;
                paused_wait = session.runtime()->paused();
                paused_tick = session.runtime()->current_tick().id.value;
                return {};
            }
            if (operation == "finish")
            {
                const auto elapsed = seconds(clock::now() - cycle_began);
                const json cycle{{"index", cycle_index},      {"kind", stage},
                                 {"elapsedSeconds", elapsed}, {"frames", cycle_frame},
                                 {"start", cycle_start},      {"end", counters(presenter, session)}};
                cycle_evidence << cycle.dump() << '\n';
                cycle_evidence.flush();
                if (!cycle_evidence) return "Cannot write QA cycle evidence";
                ++cycle_index;
                if (stage == "soak" && seconds(clock::now() - soak_began) >= soak_seconds)
                {
                    measured_soak_seconds = seconds(clock::now() - soak_began);
                    complete = true;
                    return {};
                }
                if (auto error = restart(presenter, session); !error.empty()) return error;
                if (stage == "session" && cycle_index >= cycles)
                {
                    stage = "quiet";
                    stage_frame = 0;
                    key(window, 81);
                    report["stages"]["quiet"]["start"] = counters(presenter, session);
                }
                return {};
            }
            if (operation == "click" || operation == "down" || operation == "up" || operation == "move")
            {
                if (!(input >> x >> y) || x < -32768 || x > 32767 || y < -32768 || y > 32767)
                    return "Invalid QA pointer coordinates";
                if (operation == "click" || operation == "down") pointer(WM_LBUTTONDOWN);
                if (operation == "click" || operation == "up") pointer(WM_LBUTTONUP);
                if (operation == "move") pointer(WM_MOUSEMOVE);
            }
            else if (operation == "key_down" || operation == "key_up")
            {
                if (!(input >> x) || x < 0 || x > 255) return "Invalid QA key";
                scripted_input(window, operation == "key_down" ? WM_KEYDOWN : WM_KEYUP, static_cast<WPARAM>(x));
            }
            else if (operation == "focus")
            {
                if (!(input >> x) || (x != 0 && x != 1)) return "Invalid QA focus";
                scripted_input(window, x ? WM_SETFOCUS : WM_KILLFOCUS);
            }
            else if (operation == "check_pause")
            {
                if (!(input >> x) || (x != 0 && x != 1) || session.runtime()->paused() != (x != 0))
                    return "QA pause state does not match the input script";
            }
            else if (operation == "resize")
            {
                if (!(input >> x >> y) || x < 320 || x > 3840 || y < 240 || y > 2160)
                    return "Invalid QA surface extent";
                RECT rectangle{0, 0, x, y};
                if (!AdjustWindowRectEx(&rectangle, static_cast<DWORD>(GetWindowLongPtrW(window, GWL_STYLE)), FALSE,
                                        static_cast<DWORD>(GetWindowLongPtrW(window, GWL_EXSTYLE))) ||
                    !SetWindowPos(window, nullptr, 0, 0, rectangle.right - rectangle.left,
                                  rectangle.bottom - rectangle.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE))
                    return "QA resize failed";
            }
            else
                return "Unknown QA input operation: " + operation;
            std::string trailing;
            if (input >> trailing) return "Trailing QA input arguments";
        }
        return "QA input script needs an explicit finish";
    }
};

windows_offline_qa::windows_offline_qa() = default;
windows_offline_qa::~windows_offline_qa() = default;
bool windows_offline_qa::requested() noexcept
{
    return GetEnvironmentVariableW(L"ARC_OFFLINE_QA_CONFIG", nullptr, 0) > 1;
}

std::string windows_offline_qa::start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session)
{
    try
    {
        impl_ = std::make_unique<implementation>();
        auto& state = *impl_;
        const auto path = config_path();
        if (!path.is_absolute() || std::filesystem::file_size(path) > 65536)
            return "Invalid QA configuration path/size";
        std::ifstream source(path);
        source >> state.configuration;
        const auto& config = state.configuration;
        if (config.at("format") != "arc.offline-qa-config" || integer(config, "version", 0, 1, 1) != 1)
            return "Unsupported QA configuration";
        state.output = utf8_path(config.at("outputPath").get<std::string>());
        const auto script = utf8_path(config.at("scriptPath").get<std::string>());
        if (!state.output.is_absolute() || !script.is_absolute() || std::filesystem::file_size(script) > 65536)
            return "QA output/script paths must be absolute and script bounded";
        state.warmup = integer(config, "warmupFrames", 120, 0, 100000);
        state.samples = integer(config, "sampleFrames", 1200, 1, 1000000);
        state.cycles = integer(config, "sceneCycles", 100, 1, 10000);
        state.event_interval = integer(config, "eventIntervalFrames", 120, 1, 360000);
        state.soak_seconds = config.value("soakSeconds", 1800.0);
        if (!std::isfinite(state.soak_seconds) || state.soak_seconds < 0 || state.soak_seconds > 86400)
            return "Invalid QA soak duration";
        std::ifstream commands(script);
        std::string line;
        while (std::getline(commands, line))
            state.script.push_back(std::move(line));
        if (state.script.empty() || state.script.size() > 2048) return "Invalid QA input script";
        std::filesystem::create_directories(state.output.parent_path());
        state.frames.open(state.output.parent_path() / "frames.csv");
        state.cycle_evidence.open(state.output.parent_path() / "cycles.jsonl");
        state.frames
            << "stage,cycle,frame,stageFrame,warmup,elapsedSeconds,frameMs,advanceMs,fixedPhaseMs,"
               "completedTicks,presentMs,profileFrame,gpuPassMs,gpuTimingsAvailable,gpuTimingSourceFrame,countersFrame,"
               "activeEntities,visibleMeshes,trackedBytes,allocations,deallocations,workingSetBytes,"
               "privateBytes,queuedJobs,uiDrawCalls,cpuDrawSubmissions,indirectCommands,gpuInstances,"
               "materials,textures,geometry,skinPalettes,renderWidth,renderHeight\n";
        if (!state.frames || !state.cycle_evidence) return "Cannot open QA metrics/evidence";
        const auto& capabilities = presenter.capabilities();
        state.gpu_timestamps = capabilities.gpu_timestamps;
        state.report = {
            {"format", "arc.offline-qa-report"},
            {"version", 1},
            {"completed", false},
            {"config", config},
            {"framesPath", "frames.csv"},
            {"cycles", json::array()},
            {"stages", {{"quiet", {{"measuredFrames", 0}}}, {"dense", {{"measuredFrames", 0}}}}},
            {"device",
             {{"adapter", capabilities.adapter_name},
              {"driver", capabilities.driver_name},
              {"driverVersion", capabilities.driver_version},
              {"gpuTimestamps", capabilities.gpu_timestamps}}},
            {"limitations",
             {"fixedPhaseMs includes routed-input preparation, fixed systems and tick arena resets; it is not an "
              "isolated single-system timer.",
              "GPU pass sums are newly completed backend timestamps, not GPU critical-path duration; "
              "gpuTimingSourceFrame identifies the originating submitted profileFrame.",
              "Allocation totals cover ARC tracked memory domains, not all process allocations; process memory is "
              "reported separately.",
              "Resource and job counters are sampled every 60 frames and at boundaries; countersFrame identifies their "
              "age.",
              "activeEntities counts all live ECS entities; visibleMeshes counts enabled mesh components before "
              "frustum culling. Dense entities use a preallocated pool.",
              "Frame wall time includes QA reporting and input injection; advance/present timers exclude reporting.",
              "Input routing subscription counts are not publicly exposed; repeated actions and lifecycle logs test "
              "observable cleanup.",
              "QA isolates desktop focus, keyboard, mouse and raw-input messages; only tagged scripted input is "
              "delivered, so this run does not validate ordinary desktop focus ownership."}}};
        presenter.configure_graphics_smoke();
        const auto timing = state.timing;
        session.runtime()->set_before_presentation_hook(
            [timing] { timing->fixed_phase_ms = milliseconds(clock::now() - timing->began); });
        state.began = clock::now();
        state.begin_cycle(presenter, session);
        state.active = true;
        return {};
    }
    catch (const std::exception& error)
    {
        return std::string("Cannot start offline QA: ") + error.what();
    }
}

void windows_offline_qa::before_advance() noexcept
{
    impl_->timing->began = clock::now();
    impl_->timing->fixed_phase_ms = 0;
}

std::string windows_offline_qa::after_present(void* native_window, windows_vulkan_presenter& presenter,
                                              project::packaged_runtime_session& session, double wall_seconds,
                                              double advance_milliseconds, std::uint32_t completed_ticks)
{
    try
    {
        auto& state = *impl_;
        if (!state.active || state.complete) return {};
        ++state.frame;
        ++state.stage_frame;
        ++state.cycle_frame;
        if (state.sampled_frame == 0 || state.frame - state.sampled_frame >= 60)
        {
            state.sampled_counters = counters(presenter, session);
            state.sampled_frame = state.frame;
        }
        const auto profile = presenter.profile();
        double gpu_ms{};
        for (const auto& pass : profile.pass_timings)
            gpu_ms += pass.milliseconds;
        const bool performance = state.stage == "quiet" || state.stage == "dense";
        const bool warmup = performance && state.stage_frame <= state.warmup;
        state.frames << std::setprecision(10) << state.stage << ',' << state.cycle_index << ',' << state.frame << ','
                     << state.stage_frame << ',' << warmup << ',' << seconds(clock::now() - state.began) << ','
                     << wall_seconds * 1000.0 << ',' << advance_milliseconds << ',' << state.timing->fixed_phase_ms
                     << ',' << completed_ticks << ',' << presenter.present_milliseconds() << ',' << profile.frame_index
                     << ',' << gpu_ms << ',' << (state.gpu_timestamps && profile.gpu_timings_available) << ','
                     << profile.gpu_timing_frame_index << ',' << state.sampled_frame;
        for (const auto* field : {"activeEntities", "visibleMeshes", "trackedBytes", "allocations", "deallocations",
                                  "workingSetBytes", "privateBytes", "queuedJobs"})
            state.frames << ',' << state.sampled_counters.at(field).get<std::uint64_t>();
        state.frames << ',' << profile.ui.draw_calls << ',' << profile.gpu_scene.cpu_submissions << ','
                     << profile.gpu_scene.indirect_commands;
        for (const auto* field : {"gpuInstances", "materials", "textures", "geometry", "skinPalettes"})
            state.frames << ',' << state.sampled_counters.at(field).get<std::uint64_t>();
        state.frames << ',' << profile.graph.view.render_extent.width << ',' << profile.graph.view.render_extent.height
                     << '\n';
        if (!state.frames) return "Cannot write QA frame metrics";
        const auto window = static_cast<HWND>(native_window);
        if (!performance) return state.commands(window, presenter, session);
        if (!warmup) state.report["stages"][state.stage]["measuredFrames"] = state.stage_frame - state.warmup;
        if (state.stage_frame < static_cast<std::uint64_t>(state.warmup) + state.samples)
        {
            if (state.stage == "dense" && state.stage_frame % state.event_interval == 0) key(window, 80);
            return {};
        }
        // Input is queued on the runtime, whose lifetime spans scene replacements.
        // Do not send a final dense event that would execute in the new soak world.
        state.report["stages"][state.stage]["end"] = counters(presenter, session);
        if (state.stage == "quiet")
        {
            state.stage = "dense";
            state.stage_frame = 0;
            state.sampled_frame = 0;
            key(window, 68);
            state.report["stages"]["dense"]["start"] = counters(presenter, session);
        }
        else
        {
            if (auto error = state.restart(presenter, session); !error.empty()) return error;
            state.stage = "soak";
            state.stage_frame = 0;
            state.soak_began = clock::now();
            if (state.soak_seconds == 0) state.complete = true;
        }
        return {};
    }
    catch (const std::exception& error)
    {
        return std::string("Offline QA failed: ") + error.what();
    }
}

bool windows_offline_qa::finished() const noexcept
{
    return impl_ && impl_->complete;
}

std::string windows_offline_qa::finish(std::string_view failure)
{
    try
    {
        if (!impl_) return {};
        auto& state = *impl_;
        if (!state.active) return {};
        state.frames.close();
        state.cycle_evidence.close();
        // Retaining this evidence during the soak would itself grow the process-memory metric.
        // Assemble it only after the measured runtime has shut down.
        std::ifstream cycles(state.output.parent_path() / "cycles.jsonl");
        std::string line;
        while (std::getline(cycles, line))
            state.report["cycles"].push_back(json::parse(line));
        const bool success =
            state.complete && failure.empty() && !state.frames.fail() && !state.cycle_evidence.fail() && cycles.eof();
        state.report["completed"] = success;
        state.report["failure"] = success           ? ""
                                  : failure.empty() ? "QA stopped before completion"
                                                    : std::string(failure);
        state.report["totalFrames"] = state.frame;
        state.report["elapsedSeconds"] = seconds(clock::now() - state.began);
        state.report["soakElapsedSeconds"] = state.complete ? state.measured_soak_seconds
                                             : state.soak_began == clock::time_point{}
                                                 ? 0.0
                                                 : seconds(clock::now() - state.soak_began);
        std::ofstream output(state.output);
        output << state.report.dump(2) << '\n';
        if (!output) return "Cannot publish QA report";
        return success ? std::string{} : state.report["failure"].get<std::string>();
    }
    catch (const std::exception& error)
    {
        return std::string("Cannot finish offline QA: ") + error.what();
    }
}
} // namespace arc::platform::windows
