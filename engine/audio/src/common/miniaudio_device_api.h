#pragma once

#include "audio_backend.h"

#include <miniaudio.h>

namespace arc::audio::detail
{

// Copied into each backend; startup calls may be replaced by deterministic
// failure tests without changing the callback path or opening physical devices.
struct miniaudio_device_api
{
    decltype(&ma_context_init) context_init{&ma_context_init};
    decltype(&ma_device_init) device_init{&ma_device_init};
    decltype(&ma_device_start) device_start{&ma_device_start};
};

[[nodiscard]] std::unique_ptr<audio_backend> create_miniaudio_backend(miniaudio_device_api device_api = {});

} // namespace arc::audio::detail
