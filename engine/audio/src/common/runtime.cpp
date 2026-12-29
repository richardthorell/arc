#include "audio_backend.h"

#include <utility>

namespace arc::audio
{

struct audio_runtime::implementation
{
    explicit implementation(const backend_type backend_type_value)
        : selected_backend(backend_type_value), backend(detail::create_audio_backend(backend_type_value))
    {
    }

    backend_type selected_backend = backend_type::miniaudio;
    std::unique_ptr<detail::audio_backend> backend;
    device_id playback_device = invalid_device_id;
};

audio_runtime::audio_runtime(const backend_type backend) : implementation_(std::make_unique<implementation>(backend)) {}

audio_runtime::~audio_runtime() = default;

audio_runtime::audio_runtime(audio_runtime&&) noexcept = default;

audio_runtime& audio_runtime::operator=(audio_runtime&&) noexcept = default;

runtime_error audio_runtime::initialize(const runtime_config& config) noexcept
{
    if (!implementation_ || !implementation_->backend)
    {
        return runtime_error::backend_unavailable;
    }

    shutdown();
    if (validate(config.output) != validation_error::none || config.maximum_clips == 0 || config.maximum_sources == 0 ||
        config.maximum_clips > 4096 || config.maximum_sources > 4096 || config.maximum_decoded_bytes == 0 ||
        (config.device != device_mode::default_output && config.device != device_mode::null_output &&
         config.device != device_mode::offline))
    {
        return runtime_error::invalid_configuration;
    }

    device_id playback_device = invalid_device_id;
    const runtime_error error = implementation_->backend->initialize(config, playback_device);
    if (error != runtime_error::none)
    {
        return error;
    }

    implementation_->playback_device = playback_device;
    return runtime_error::none;
}

void audio_runtime::shutdown() noexcept
{
    if (!implementation_ || !implementation_->backend)
    {
        return;
    }

    implementation_->backend->shutdown();
    implementation_->playback_device = invalid_device_id;
}

bool audio_runtime::initialized() const noexcept
{
    return implementation_ && implementation_->backend && implementation_->backend->initialized();
}

backend_type audio_runtime::backend() const noexcept
{
    return implementation_ ? implementation_->selected_backend : backend_type::miniaudio;
}

device_id audio_runtime::playback_device() const noexcept
{
    return implementation_ ? implementation_->playback_device : invalid_device_id;
}

clip_load_result audio_runtime::load_wav(std::span<const std::byte> encoded)
{
    return initialized() ? implementation_->backend->load_wav(encoded)
                         : clip_load_result{.error = runtime_error::not_initialized};
}

clip_info audio_runtime::describe(clip_id clip) const noexcept
{
    return initialized() ? implementation_->backend->describe(clip) : clip_info{};
}

bool audio_runtime::unload(clip_id clip) noexcept
{
    return initialized() && implementation_->backend->unload(clip);
}

playback_result audio_runtime::play(clip_id clip, const source_definition& definition, const source_state& state)
{
    return initialized() ? implementation_->backend->play(clip, definition, state)
                         : playback_result{.error = runtime_error::not_initialized};
}

bool audio_runtime::stop(source_id source) noexcept
{
    return initialized() && implementation_->backend->stop(source);
}

void audio_runtime::stop_all() noexcept
{
    if (initialized()) implementation_->backend->stop_all();
}

bool audio_runtime::playing(source_id source) const noexcept
{
    return initialized() && implementation_->backend->playing(source);
}

void audio_runtime::collect_finished() noexcept
{
    if (initialized()) implementation_->backend->collect_finished();
}

bool audio_runtime::set_listener(const listener_state& listener) noexcept
{
    return initialized() && implementation_->backend->set_listener(listener);
}

bool audio_runtime::set_source(source_id source, const source_state& state) noexcept
{
    return initialized() && implementation_->backend->set_source(source, state);
}

bool audio_runtime::mix(std::span<float> samples) noexcept
{
    return initialized() && implementation_->backend->mix(samples);
}

runtime_statistics audio_runtime::statistics() const noexcept
{
    return initialized() ? implementation_->backend->statistics() : runtime_statistics{};
}

} // namespace arc::audio
