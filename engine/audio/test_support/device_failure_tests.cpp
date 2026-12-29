#include "miniaudio_device_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

ma_result null_context(const ma_backend*, ma_uint32, const ma_context_config* config, ma_context* context)
{
    const ma_backend backend = ma_backend_null;
    return ma_context_init(&backend, 1, config, context);
}

ma_result fail_context(const ma_backend*, ma_uint32, const ma_context_config*, ma_context*)
{
    return MA_NO_DEVICE;
}

ma_result fail_device_open(ma_context*, const ma_device_config*, ma_device*)
{
    return MA_NO_DEVICE;
}

ma_result fail_device_start(ma_device*)
{
    return MA_ERROR;
}

std::vector<std::byte> wave()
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
    number(36 + 960, 4);
    text("WAVE");
    text("fmt ");
    number(16, 4);
    number(1, 2);
    number(1, 2);
    number(48000, 4);
    number(96000, 4);
    number(2, 2);
    number(16, 2);
    text("data");
    number(960, 4);
    for (unsigned frame = 0; frame < 480; ++frame)
        number(frame % 48 < 24 ? 4096 : 61440, 2);
    return bytes;
}
} // namespace

int main()
{
    using namespace arc::audio;
    using namespace arc::audio::detail;
    try
    {
        struct failure_case
        {
            miniaudio_device_api api;
            device_mode mode;
            runtime_error error;
        };
        const std::array cases{failure_case{{.context_init = fail_context},
                                            device_mode::default_output,
                                            runtime_error::device_initialization_failed},
                               failure_case{{.context_init = null_context},
                                            device_mode::default_output,
                                            runtime_error::device_initialization_failed},
                               failure_case{{.context_init = null_context, .device_init = fail_device_open},
                                            device_mode::null_output,
                                            runtime_error::device_initialization_failed},
                               failure_case{{.context_init = null_context, .device_start = fail_device_start},
                                            device_mode::null_output,
                                            runtime_error::device_start_failed}};
        const auto encoded = wave();
        std::array<float, 1024 * 2> samples{};
        for (const auto& test : cases)
        {
            auto backend = create_miniaudio_backend(test.api);
            require(backend != nullptr, "Private backend creation failed");
            for (unsigned cycle = 0; cycle < 4; ++cycle)
            {
                device_id device = 99;
                require(backend->initialize({.device = test.mode}, device) == test.error,
                        "Device failure did not return its typed error");
                const auto failed = backend->statistics();
                require(!backend->initialized() && device == invalid_device_id && failed.clips == 0 &&
                            failed.sources == 0 && failed.decoded_bytes == 0 && failed.device_non_silent_samples == 0,
                        "Device failure retained initialized audio or owned resources");
                require(backend->initialize({.device = device_mode::offline}, device) == runtime_error::none &&
                            backend->initialized() && device == invalid_device_id,
                        "Explicit offline recovery after device failure failed");
                const auto clip = backend->load_wav(encoded);
                require(clip.error == runtime_error::none && backend->describe(clip.clip).frames == 480,
                        "Recovered mixer did not decode PCM");
                const auto source = backend->play(clip.clip, {.gain = 0.1F, .spatialized = false}, {});
                require(source.error == runtime_error::none && backend->mix(samples),
                        "Recovered mixer could not play decoded PCM");
                require(std::all_of(samples.begin(), samples.end(), [](float value) { return std::isfinite(value); }) &&
                            std::any_of(samples.begin(), samples.end(), [](float value) { return value != 0; }) &&
                            backend->statistics().non_silent_samples > 0 &&
                            backend->statistics().device_non_silent_samples == 0,
                        "Recovered output was empty, invalid, or claimed physical delivery");
                // Leave the clip/voice resident: the next failed initialization
                // must release the previous recovered session too.
            }
            backend->shutdown();
            backend->shutdown();
            require(!backend->initialized() && backend->statistics().decoded_bytes == 0 &&
                        backend->statistics().sources == 0 && backend->statistics().clips == 0,
                    "Recovered backend shutdown retained resources");
        }
        std::cout << "Device context/open/start failures, null fallback rejection and offline PCM recovery passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
