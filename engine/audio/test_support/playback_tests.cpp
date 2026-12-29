#include <arc/audio/audio.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

std::vector<std::byte> wave(std::uint32_t sample_rate = 48000)
{
    std::vector<std::byte> bytes;
    const auto text = [&](const char* value)
    {
        for (unsigned index = 0; index < 4; ++index)
            bytes.push_back(static_cast<std::byte>(value[index]));
    };
    const auto number = [&](std::uint32_t value, unsigned count)
    {
        for (unsigned index = 0; index < count; ++index)
            bytes.push_back(static_cast<std::byte>((value >> (index * 8)) & 255));
    };
    text("RIFF");
    number(36 + 9600, 4);
    text("WAVE");
    text("fmt ");
    number(16, 4);
    number(1, 2);
    number(1, 2);
    number(sample_rate, 4);
    number(sample_rate * 2, 4);
    number(2, 2);
    number(16, 2);
    text("data");
    number(9600, 4);
    for (unsigned frame = 0; frame < 4800; ++frame)
        number(static_cast<std::uint16_t>(static_cast<std::int16_t>(frame % 192 < 96 ? 4096 : -4096)), 2);
    return bytes;
}

std::array<double, 2> energy(const std::vector<float>& samples)
{
    std::array<double, 2> result{};
    for (std::size_t index = 0; index < samples.size(); ++index)
    {
        require(std::isfinite(samples[index]), "Mixer emitted non-finite samples");
        result[index % 2] += static_cast<double>(samples[index]) * samples[index];
    }
    return result;
}
} // namespace

int main()
{
    using namespace arc::audio;
    try
    {
        audio_runtime runtime;
        auto bytes = wave();
        require(runtime.load_wav(bytes).error == runtime_error::not_initialized, "Decode before initialize succeeded");
        require(runtime.play(1).error == runtime_error::not_initialized, "Play without a device policy succeeded");
        runtime_config config{.device = device_mode::offline, .maximum_clips = 2, .maximum_sources = 2};
        require(runtime.initialize(config) == runtime_error::none, "Offline initialization failed");
        require(runtime.playback_device() == invalid_device_id, "Offline mixer claimed a physical device");
        require(runtime.set_listener({}), "Listener initialization failed");
        const auto clip = runtime.load_wav(bytes);
        require(clip.error == runtime_error::none && clip.clip != 0, "PCM WAV decode failed");
        require(runtime.describe(clip.clip).frames == 4800 && runtime.describe(clip.clip).channels == 1,
                "Decoded duration/channel count changed");
        require(runtime.statistics().decoded_bytes == 4800 * sizeof(float), "Decoded memory accounting failed");
        auto truncated = wave();
        truncated.resize(truncated.size() - 400);
        require(runtime.load_wav(truncated).error == runtime_error::decode_failed &&
                    runtime.statistics().decoded_bytes == 4800 * sizeof(float),
                "Truncated declared PCM was retained or misaccounted");
        for (const auto source_rate : {44100u, 24000u})
        {
            const auto resampled = runtime.load_wav(wave(source_rate));
            require(resampled.error == runtime_error::none, "Valid WAV resampling was rejected as a short read");
            const auto info = runtime.describe(resampled.clip);
            require(info.sample_rate == 48000 && info.frames > 4800 &&
                        std::abs(static_cast<double>(info.frames) / info.sample_rate - 4800.0 / source_rate) <
                            2.0 / info.sample_rate,
                    "Resampled WAV duration is incorrect");
            require(runtime.unload(resampled.clip) && runtime.statistics().decoded_bytes == 4800 * sizeof(float),
                    "Resampled clip exceeded retained PCM accounting");
        }
        std::fill(bytes.begin(), bytes.end(), std::byte{});
        require(runtime.load_wav(bytes).error == runtime_error::decode_failed, "Malformed source decoded");
        require(runtime.play(clip.clip + 100).error == runtime_error::invalid_clip, "Unknown clip was accepted");
        source_definition definition{.spatialized = true, .min_distance = 1, .max_distance = 20};
        const auto left = runtime.play(clip.clip, definition, {.position = {-3, 0, 0}});
        require(left.error == runtime_error::none && runtime.playing(left.source), "Spatial source did not start");
        require(!runtime.unload(clip.clip), "Live voice lost backing PCM");
        std::vector<float> samples(1024 * 2);
        require(runtime.mix(samples), "Offline mix failed");
        const auto left_energy = energy(samples);
        require(left_energy[0] > left_energy[1] * 1.5 && left_energy[0] > 0.01,
                "Left source did not produce left-biased decoded output");
        require(runtime.playing(left.source), "Source ended before its duration");
        require(runtime.stop(left.source) && !runtime.stop(left.source), "Stale source handle was accepted");
        const auto right = runtime.play(clip.clip, definition, {.position = {3, 0, 0}});
        require(right.source != left.source && !runtime.playing(left.source), "Source identity was reused");
        require(runtime.mix(samples), "Right source mix failed");
        const auto right_energy = energy(samples);
        require(right_energy[1] > right_energy[0] * 1.5 && right_energy[1] > 0.01,
                "Right source did not produce right-biased decoded output");
        require(runtime.set_source(right.source, {.position = {19, 0, 0}}), "Source movement failed");
        // Spatial gain changes are smoothed over a mixing block. Measure the
        // settled distance response after consuming that transition.
        require(runtime.mix(samples), "Attenuation transition mix failed");
        require(runtime.mix(samples), "Attenuated mix failed");
        const auto far_energy = energy(samples);
        require(far_energy[0] + far_energy[1] < (right_energy[0] + right_energy[1]) * 0.15,
                "Distance attenuation did not reduce the signal");
        samples.resize(6000 * 2);
        require(runtime.mix(samples), "Completion mix failed");
        require(!runtime.playing(right.source), "One-shot remained playing after its duration");
        runtime.collect_finished();
        require(runtime.statistics().sources == 0, "Finished source was not collected");
        require(runtime.mix(samples), "Ended source mix failed");
        const auto tail_energy = energy(samples);
        require(tail_energy[0] == 0 && tail_energy[1] == 0, "Ended source kept emitting output");

        definition.looping = true;
        const auto first = runtime.play(clip.clip, definition);
        const auto second = runtime.play(clip.clip, definition);
        require(first.source && second.source && first.source != second.source, "Repeated play shared a cursor");
        require(runtime.play(clip.clip, definition).error == runtime_error::resource_limit,
                "Source capacity was exceeded");
        require(runtime.mix(samples) && runtime.playing(first.source) && runtime.playing(second.source),
                "Looped sources ended early");
        require(runtime.stop(first.source) && runtime.playing(second.source), "Stopping one voice stopped another");
        runtime.stop_all();
        require(runtime.statistics().sources == 0, "Stop all leaked sources");
        definition.looping = false;
        definition.spatialized = false;
        definition.pitch = 2;
        const auto fast = runtime.play(clip.clip, definition);
        samples.resize(3000 * 2);
        require(runtime.mix(samples) && !runtime.playing(fast.source), "Pitch did not change playback duration");
        runtime.collect_finished();

        for (unsigned cycle = 0; cycle < 128; ++cycle)
        {
            const auto playback = runtime.play(clip.clip);
            require(playback.error == runtime_error::none, "Repeated playback failed");
            require(runtime.stop(playback.source), "Repeated cleanup failed");
            require(runtime.statistics().sources == 0 && runtime.statistics().decoded_bytes == 4800 * sizeof(float),
                    "Repeated playback grew retained resources");
        }
        require(!runtime.set_source(second.source, {}), "Stale source update succeeded");
        require(!runtime.set_listener({.position = {std::numeric_limits<float>::infinity(), 0, 0}}),
                "Invalid listener accepted");
        require(runtime.play(clip.clip, {.bus = 2}).error == runtime_error::invalid_source,
                "Unimplemented bus routing silently accepted");
        require(runtime.statistics().non_silent_samples > 0 && runtime.statistics().device_non_silent_samples == 0,
                "Offline output telemetry claimed device playback");
        require(runtime.unload(clip.clip) && !runtime.unload(clip.clip), "Clip ownership or stale identity failed");
        require(runtime.statistics().decoded_bytes == 0, "Unloaded PCM stayed resident");
        require(runtime.load_wav(wave()).clip != clip.clip, "Clip ID was reused");
        runtime.shutdown();
        require(!runtime.initialized() && runtime.statistics().sources == 0 && runtime.statistics().clips == 0,
                "Shutdown retained audio resources");
        require(runtime.initialize(config) == runtime_error::none, "Restart failed");
        const auto restarted = runtime.load_wav(wave());
        require(restarted.clip != clip.clip && runtime.play(clip.clip).error == runtime_error::invalid_clip,
                "Handle from previous session became live");
        config.maximum_decoded_bytes = 32;
        require(runtime.initialize(config) == runtime_error::none &&
                    runtime.load_wav(wave()).error == runtime_error::resource_limit,
                "Decode ignored the memory budget");
        config.maximum_decoded_bytes = 4800 * sizeof(float);
        require(runtime.initialize(config) == runtime_error::none &&
                    runtime.load_wav(wave()).error == runtime_error::none &&
                    runtime.load_wav(wave()).error == runtime_error::resource_limit &&
                    runtime.statistics().decoded_bytes == config.maximum_decoded_bytes,
                "Decoded PCM retained more memory than the configured budget");
        config.device = static_cast<device_mode>(255);
        require(runtime.initialize(config) == runtime_error::invalid_configuration && !runtime.initialized(),
                "Invalid device policy retained a live runtime");
        audio_runtime unavailable(static_cast<backend_type>(255));
        require(unavailable.initialize() == runtime_error::backend_unavailable && !unavailable.initialized() &&
                    unavailable.play(clip.clip).error == runtime_error::not_initialized,
                "Unavailable backend did not fail safely");
        std::cout << "Decoded WAV spatial output, timing, capacity, stale handles and 128 cleanup cycles passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
