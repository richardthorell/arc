#pragma once

#include <arc/audio/audio.h>

#include <memory>

namespace arc::audio::detail
{

class audio_backend
{
public:
    virtual ~audio_backend() = default;

    virtual runtime_error initialize(const runtime_config& config, device_id& playback_device) noexcept = 0;
    virtual void shutdown() noexcept = 0;
    [[nodiscard]] virtual bool initialized() const noexcept = 0;
    [[nodiscard]] virtual clip_load_result load_wav(std::span<const std::byte> encoded) = 0;
    [[nodiscard]] virtual clip_info describe(clip_id clip) const noexcept = 0;
    [[nodiscard]] virtual bool unload(clip_id clip) noexcept = 0;
    [[nodiscard]] virtual playback_result play(clip_id clip, const source_definition& definition,
                                               const source_state& state) = 0;
    [[nodiscard]] virtual bool stop(source_id source) noexcept = 0;
    virtual void stop_all() noexcept = 0;
    [[nodiscard]] virtual bool playing(source_id source) const noexcept = 0;
    virtual void collect_finished() noexcept = 0;
    [[nodiscard]] virtual bool set_listener(const listener_state& listener) noexcept = 0;
    [[nodiscard]] virtual bool set_source(source_id source, const source_state& state) noexcept = 0;
    [[nodiscard]] virtual bool mix(std::span<float> samples) noexcept = 0;
    [[nodiscard]] virtual runtime_statistics statistics() const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<audio_backend> create_audio_backend(backend_type backend);

} // namespace arc::audio::detail
