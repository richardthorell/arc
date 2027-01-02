#include "windows_benchmark.h"

#include <arc/project/runtime_benchmark_service.h>
#include <nlohmann/json.hpp>
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <set>
#include <thread>
#include <vector>

namespace arc::platform::windows
{
namespace
{
using clock = std::chrono::steady_clock;
using json = nlohmann::json;
double ms(clock::duration value)
{
    return std::chrono::duration<double, std::milli>(value).count();
}
json statistics(const std::vector<double>& values)
{
    const auto summary = project::summarize_benchmark_timings(values);
    if (!summary) return nullptr;
    return {{"samples", summary->samples},        {"meanMs", summary->mean_ms},
            {"medianMs", summary->median_ms},     {"p95Ms", summary->p95_ms},
            {"p99Ms", summary->p99_ms},           {"maximumMs", summary->maximum_ms},
            {"averageFps", summary->average_fps}, {"onePercentLowFps", summary->one_percent_low_fps}};
}
} // namespace

struct windows_benchmark::implementation
{
    struct sample
    {
        double elapsed{}, frame{}, advance{}, present{}, gpu{};
        std::uint64_t profile_frame{}, gpu_frame{}, private_bytes{}, working_set{}, texture_bytes{};
        std::uint64_t draws{};
        std::uint32_t pipelines{}, uploads{}, requested_mips{};
        bool gpu_valid{};
        double extraction{}, submission{}, backend_present{};
        render::render_backend_cpu_profile cpu;
        std::uint64_t submitted_conventional_triangles{};
    };
    project::runtime_benchmark_service* service{};
    project::runtime_benchmark_options options;
    std::vector<sample> samples;
    json report;
    std::filesystem::path csv;
    clock::time_point began{}, previous_present{};
    bool started{}, completed{}, capture_requested{}, captured{};
    std::uint64_t private_bytes{}, working_set{}, peak_private{}, peak_working_set{}, presentations{};
};

windows_benchmark::windows_benchmark() : impl_(std::make_unique<implementation>()) {}
windows_benchmark::~windows_benchmark() = default;

std::string windows_benchmark::start(windows_vulkan_presenter& presenter, project::packaged_runtime_session& session,
                                     double startup_ms)
{
    try
    {
        auto& state = *impl_;
        state.service = session.runtime()->services().find<project::runtime_benchmark_service>(
            project::runtime_benchmark_service_id);
        if (!state.service) return "Benchmark launch service is unavailable";
        state.options = state.service->options;
        const auto& options = state.options;
        state.csv = options.report;
        state.csv.replace_extension("frames.csv");
        std::filesystem::create_directories(options.report.parent_path());
        auto claim = options.report;
        claim += ".run";
        if (std::filesystem::exists(options.report) || std::filesystem::exists(state.csv) ||
            !std::filesystem::create_directory(claim))
            return "Benchmark output already exists; select a new report path";
        if (options.capture_directory && !std::filesystem::create_directory(*options.capture_directory))
            return "Benchmark capture directory already exists";
        presenter.configure_graphics_smoke(); // Freeze native resolution; no capture is enabled by this policy.
        const auto& caps = presenter.capabilities();
        state.report = {
            {"format", "arc.benchmark"},
            {"formatVersion", 1},
            {"configuration", session.boot().launch.manifest.target.configuration},
            {"projectGuid", session.boot().launch.manifest.project_guid},
            {"bookmark", options.bookmark},
            {"mode", options.capture_directory ? "capture" : "timing"},
            {"durationSeconds", options.duration_seconds},
            {"warmupSeconds", options.warmup_seconds},
            {"width", options.width},
            {"height", options.height},
            {"nativeResolution", true},
            {"startupAndHydrationMs", startup_ms},
            {"hardwareThreads", std::thread::hardware_concurrency()},
            {"gpu", caps.adapter_name},
            {"driver", caps.driver_name},
            {"driverVersion", caps.driver_version},
            {"gpuTimestampSupport", caps.gpu_timestamps},
            {"limitations",
             {"GPU pass sums are not critical-path GPU duration; originating frame IDs are retained.",
              "CPU synchronization metrics measure API call duration, not display latency. Acquisition/fence waits "
              "and queue-present calls are separate; resource preparation may contain additional waits.",
              "Process memory is sampled every 60 presentations. Conventional triangle counts precede GPU visibility "
              "and exclude virtual geometry and repeated shadow/depth draws. Pipeline time covers compiled material "
              "creation calls, not all pipeline preparation or offline shader compilation.",
              "Scene draw counts are extraction submissions, excluding additional shadow/depth pass commands. "
              "Texture bytes cover managed streaming only, not total GPU allocation.",
              "Frame intervals include loop and instrumentation overhead; capture-mode timings are diagnostic only."}}};
        state.began = clock::now();
        state.started = true;
        return {};
    }
    catch (const std::exception& error)
    {
        return std::string("Cannot start benchmark: ") + error.what();
    }
}

void windows_benchmark::before_advance()
{
    auto& state = *impl_;
    if (!state.started || state.completed) return;
    state.service->elapsed_seconds =
        std::max(0.0, ms(clock::now() - state.began) / 1000.0 - state.service->options.warmup_seconds);
}

std::string windows_benchmark::after_present(windows_vulkan_presenter& presenter, double advance_ms)
{
    try
    {
        auto& state = *impl_;
        if (!state.started || state.completed) return {};
        const auto now = clock::now();
        const auto& options = state.service->options;
        const auto elapsed = ms(now - state.began) / 1000.0;
        const auto profile = presenter.profile();
        if (!state.service->view_selected) return "Project did not accept the requested benchmark view";
        if (profile.validation_error_count) return "Vulkan validation errors occurred during the benchmark";
        state.report["validationErrors"] = profile.validation_error_count;
        if (!options.capture_directory && profile.validation_enabled)
            return "Timing run requires validation to be disabled";
        if (options.capture_directory && !profile.validation_enabled)
            return "Capture run requires Vulkan validation to be available and enabled";
        if (profile.graph.view.render_extent.width != options.width ||
            profile.graph.view.render_extent.height != options.height)
            return "Actual render extent differs from the requested benchmark resolution";
        if (state.presentations++ % 60 == 0)
        {
            state.report["projectMetrics"] = state.service->project_metrics;
            PROCESS_MEMORY_COUNTERS_EX memory{};
            memory.cb = sizeof(memory);
            if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),
                                      sizeof(memory)))
                return "Cannot sample benchmark process memory";
            state.private_bytes = memory.PrivateUsage;
            state.working_set = memory.WorkingSetSize;
            state.peak_private = std::max(state.peak_private, state.private_bytes);
            state.peak_working_set =
                std::max(state.peak_working_set, static_cast<std::uint64_t>(memory.PeakWorkingSetSize));
        }
        if (state.previous_present == clock::time_point{})
        {
            // Pipeline preparation can dominate the first submitted frame.
            // Preserve that cost, then begin the requested warmup interval.
            state.report["firstPresentationMs"] = elapsed * 1000.0;
            state.report["validationEnabled"] = profile.validation_enabled;
            state.report["firstPresentationCompiledPipelineCreationMs"] =
                profile.cpu.available ? json(profile.cpu.compiled_pipeline_creation_ms) : json(nullptr);
            state.report["firstPresentationCompiledPipelineCreations"] = profile.compiled_material_pipeline_creations;
            state.began = now;
            state.previous_present = now;
            return {};
        }
        if (elapsed >= options.warmup_seconds)
        {
            if (state.samples.size() >= 2'000'000) return "Benchmark sample limit reached";
            double gpu{};
            for (const auto& pass : profile.pass_timings)
                gpu += pass.milliseconds;
            const auto& work = presenter.presentation_work();
            state.samples.push_back({elapsed - options.warmup_seconds,
                                     ms(now - state.previous_present),
                                     advance_ms,
                                     presenter.present_milliseconds(),
                                     gpu,
                                     profile.frame_index,
                                     profile.gpu_timing_frame_index,
                                     state.private_bytes,
                                     state.working_set,
                                     profile.texture_streaming.gpu_resident_bytes,
                                     work.scene_submitted_draws,
                                     profile.compiled_material_pipeline_creations,
                                     profile.gpu_scene.uploaded_instances,
                                     profile.texture_streaming.requested_mips,
                                     profile.gpu_timings_available,
                                     work.extraction_ms,
                                     work.submission_ms,
                                     work.backend_present_ms,
                                     profile.cpu,
                                     profile.submitted_conventional_triangles});
            if (options.capture_directory && !state.capture_requested)
            {
                presenter.request_graphics_capture(1, true);
                state.capture_requested = true;
            }
        }
        state.previous_present = now;
        if (state.capture_requested && !state.captured)
        {
            const auto capture = presenter.capture();
            if (capture.available && capture.capture_id == 1)
            {
                if (!capture.succeeded) return "Benchmark capture failed";
                json channels = json::array();
                for (const auto& image : capture.images)
                {
                    const auto name = std::to_string(static_cast<unsigned>(image.channel)) + ".raw";
                    std::ofstream file(*options.capture_directory / name, std::ios::binary);
                    file.write(reinterpret_cast<const char*>(image.data.data()),
                               static_cast<std::streamsize>(image.data.size()));
                    if (!file) return "Cannot write benchmark capture";
                    channels.push_back({{"file", name},
                                        {"channel", static_cast<unsigned>(image.channel)},
                                        {"format", static_cast<unsigned>(image.format)},
                                        {"width", image.width},
                                        {"height", image.height}});
                }
                const auto& camera = capture.camera;
                state.report["capture"] = {
                    {"frame", capture.frame_index},
                    {"channels", channels},
                    {"builtinShaderBundle", capture.builtin_shader_bundle},
                    {"cameraPosition", {camera.position[0], camera.position[1], camera.position[2]}},
                    {"cameraForward", {camera.forward[0], camera.forward[1], camera.forward[2]}},
                    {"nearPlane", camera.near_plane},
                    {"farPlane", camera.far_plane},
                    {"gpuVisibility",
                     {{"enabled", capture.profile.gpu_scene.enabled},
                      {"hzb", capture.profile.gpu_scene.hzb_occlusion},
                      {"historyValid", capture.profile.gpu_scene.history_valid},
                      {"candidates", capture.profile.gpu_scene.candidate_instances},
                      {"frustumRejected", capture.profile.gpu_scene.frustum_rejected},
                      {"occlusionRejected", capture.profile.gpu_scene.occlusion_rejected},
                      {"fallback", capture.profile.gpu_scene.fallback_reason}}},
                    {"compiledGbufferDraws", capture.profile.compiled_gbuffer_draws},
                    {"compiledForwardDraws", capture.profile.compiled_forward_draws},
                    {"exposureValid", capture.exposure_valid},
                    {"exposureEV100", capture.exposure_ev100},
                    {"exposureMultiplier", capture.exposure_multiplier},
                    {"diagnostics", capture.diagnostics}};
                state.captured = true;
            }
        }
        if (elapsed >= options.warmup_seconds + options.duration_seconds)
        {
            if (options.capture_directory && !state.captured) return "Benchmark ended before its capture completed";
            state.completed = true;
            state.report["projectMetrics"] = state.service->project_metrics;
            state.service->completed = true;
        }
        return {};
    }
    catch (const std::exception& error)
    {
        return std::string("Benchmark failed: ") + error.what();
    }
}

bool windows_benchmark::auto_exit() const noexcept
{
    return impl_->completed && impl_->service->options.auto_exit;
}

std::string windows_benchmark::finish(std::string_view failure)
{
    auto& state = *impl_;
    if (!state.started) return {};
    try
    {
        std::vector<double> frames, advance, present, gpu, extraction, submission, backend_present;
        std::vector<double> resource_wait, acquire, fence_wait, queue_submit, queue_present, pipeline_creation;
        std::set<std::uint64_t> gpu_frames;
        std::ofstream csv(state.csv);
        csv << "elapsedSeconds,frameMs,advanceMs,presentMs,gpuPassSumMs,profileFrame,gpuSourceFrame,gpuValid,"
               "privateBytes,workingSetBytes,streamedTextureResidentBytes,sceneSubmittedDraws,pipelineCreations,"
               "uploadedInstances,"
               "requestedMips,extractionMs,submissionMs,backendPresentIncludingWaitsMs,cpuApiTimingsAvailable,"
               "submissionResourceWaitMs,acquireMs,frameFenceWaitMs,queueSubmitMs,queuePresentMs,"
               "compiledPipelineCreationMs,sceneSubmittedConventionalTriangles\n";
        for (const auto& sample : state.samples)
        {
            frames.push_back(sample.frame);
            advance.push_back(sample.advance);
            present.push_back(sample.present);
            extraction.push_back(sample.extraction);
            submission.push_back(sample.submission);
            backend_present.push_back(sample.backend_present);
            if (sample.cpu.available)
            {
                resource_wait.push_back(sample.cpu.submission_resource_wait_ms);
                acquire.push_back(sample.cpu.acquire_ms);
                fence_wait.push_back(sample.cpu.frame_fence_wait_ms);
                queue_submit.push_back(sample.cpu.queue_submit_ms);
                queue_present.push_back(sample.cpu.queue_present_ms);
                pipeline_creation.push_back(sample.cpu.compiled_pipeline_creation_ms);
            }
            if (sample.gpu_valid && sample.gpu > 0 && gpu_frames.insert(sample.gpu_frame).second)
                gpu.push_back(sample.gpu);
            csv << std::setprecision(10) << sample.elapsed << ',' << sample.frame << ',' << sample.advance << ','
                << sample.present << ',' << sample.gpu << ',' << sample.profile_frame << ',' << sample.gpu_frame << ','
                << sample.gpu_valid << ',' << sample.private_bytes << ',' << sample.working_set << ','
                << sample.texture_bytes << ',' << sample.draws << ',' << sample.pipelines << ',' << sample.uploads
                << ',' << sample.requested_mips << ',' << sample.extraction << ',' << sample.submission << ','
                << sample.backend_present << ',' << sample.cpu.available << ','
                << sample.cpu.submission_resource_wait_ms << ',' << sample.cpu.acquire_ms << ','
                << sample.cpu.frame_fence_wait_ms << ',' << sample.cpu.queue_submit_ms << ','
                << sample.cpu.queue_present_ms << ',' << sample.cpu.compiled_pipeline_creation_ms << ','
                << sample.submitted_conventional_triangles << '\n';
        }
        if (!csv) return "Cannot write benchmark frame metrics";
        state.report["completed"] = state.completed && failure.empty() && !frames.empty();
        state.report["failure"] =
            failure.empty() && !state.completed ? "Run ended before the requested duration" : std::string(failure);
        state.report["frame"] = statistics(frames);
        state.report["cpuAdvance"] = statistics(advance);
        state.report["cpuPresentIncludingWaits"] = statistics(present);
        state.report["cpuExtraction"] = statistics(extraction);
        state.report["cpuSubmission"] = statistics(submission);
        state.report["backendPresentIncludingWaits"] = statistics(backend_present);
        state.report["gpuPassSum"] = statistics(gpu);
        state.report["cpuApiTimings"] = {{"submissionResourceWait", statistics(resource_wait)},
                                         {"acquire", statistics(acquire)},
                                         {"frameFenceWait", statistics(fence_wait)},
                                         {"queueSubmit", statistics(queue_submit)},
                                         {"queuePresent", statistics(queue_present)},
                                         {"compiledPipelineCreation", statistics(pipeline_creation)}};
        state.report["gpuVisibleTriangles"] = nullptr;
        if (!state.samples.empty())
        {
            const auto [minimum, maximum] = std::minmax_element(
                state.samples.begin(), state.samples.end(), [](const auto& a, const auto& b)
                { return a.submitted_conventional_triangles < b.submitted_conventional_triangles; });
            state.report["sceneSubmittedConventionalTriangles"] = {
                {"minimum", minimum->submitted_conventional_triangles},
                {"maximum", maximum->submitted_conventional_triangles}};
        }
        state.report["peakSampledPrivateBytes"] = state.peak_private;
        state.report["peakWorkingSetBytes"] = state.peak_working_set;
        std::ofstream report(state.options.report);
        report << state.report.dump(2) << '\n';
        if (!report) return "Cannot write benchmark report";
        return state.report["completed"].get<bool>() ? std::string{} : "Benchmark acceptance did not complete";
    }
    catch (const std::exception& error)
    {
        return std::string("Cannot finish benchmark: ") + error.what();
    }
}
} // namespace arc::platform::windows
