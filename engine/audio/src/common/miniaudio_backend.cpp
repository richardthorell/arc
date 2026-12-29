#include "miniaudio_device_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace arc::audio::detail
{
namespace
{

ma_format to_miniaudio_format(sample_format format) noexcept
{
    switch (format)
    {
        case sample_format::signed_16:
            return ma_format_s16;
        case sample_format::signed_24:
            return ma_format_s24;
        case sample_format::float_32:
            return ma_format_f32;
    }
    return ma_format_unknown;
}

bool finite(const math::vector<float, 3>& value) noexcept
{
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

struct decoded_clip
{
    clip_id id{};
    clip_info info{};
    std::vector<float> samples;
};

struct voice
{
    source_id id{};
    clip_id clip{};
    ma_audio_buffer_ref buffer{};
    ma_sound sound{};
    bool buffer_initialized{}, sound_initialized{};

    ~voice()
    {
        // Detachment synchronizes with the graph before the backing PCM may die.
        if (sound_initialized) ma_sound_uninit(&sound);
        if (buffer_initialized) ma_audio_buffer_ref_uninit(&buffer);
    }
};

class miniaudio_backend final : public audio_backend
{
public:
    explicit miniaudio_backend(miniaudio_device_api device_api) noexcept : device_api_(device_api) {}

    ~miniaudio_backend() override
    {
        shutdown();
    }

    runtime_error initialize(const runtime_config& config, device_id& playback_device) noexcept override
    {
        shutdown();
        config_ = config;
        playback_device = invalid_device_id;
        mixed_frames_.store(0);
        non_silent_samples_.store(0);
        device_non_silent_samples_.store(0);
        ma_engine_config engine_config = ma_engine_config_init();
        engine_config.noDevice = MA_TRUE;
        engine_config.channels = config.output.channel_count;
        engine_config.sampleRate = config.output.sample_rate;
        engine_config.listenerCount = 1;
        if (ma_engine_init(&engine_config, &engine_) != MA_SUCCESS) return runtime_error::backend_initialization_failed;
        engine_initialized_ = true;
        if (config.device == device_mode::offline) return runtime_error::none;

        const ma_backend null_backend = ma_backend_null;
        const auto result = config.device == device_mode::null_output
                                ? device_api_.context_init(&null_backend, 1, nullptr, &context_)
                                : device_api_.context_init(nullptr, 0, nullptr, &context_);
        if (result != MA_SUCCESS)
        {
            shutdown();
            return runtime_error::device_initialization_failed;
        }
        context_initialized_ = true;
        // miniaudio may silently choose its null backend when hardware is absent.
        // ARC reports this so the application can choose its own no-device policy.
        if (config.device == device_mode::default_output && context_.backend == ma_backend_null)
        {
            shutdown();
            return runtime_error::device_initialization_failed;
        }
        auto device_config = ma_device_config_init(ma_device_type_playback);
        device_config.playback.format = to_miniaudio_format(config.output.format);
        device_config.playback.channels = config.output.channel_count;
        device_config.sampleRate = config.output.sample_rate;
        device_config.dataCallback = &callback;
        device_config.pUserData = this;
        if (device_api_.device_init(&context_, &device_config, &device_) != MA_SUCCESS)
        {
            shutdown();
            return runtime_error::device_initialization_failed;
        }
        device_initialized_ = true;
        if (device_api_.device_start(&device_) != MA_SUCCESS)
        {
            shutdown();
            return runtime_error::device_start_failed;
        }
        device_started_ = true;
        playback_device = 1;
        return runtime_error::none;
    }

    void shutdown() noexcept override
    {
        if (device_started_) (void)ma_device_stop(&device_);
        device_started_ = false;
        if (device_initialized_) ma_device_uninit(&device_);
        device_initialized_ = false;
        voices_.clear();
        clips_.clear();
        decoded_bytes_ = 0;
        if (engine_initialized_) ma_engine_uninit(&engine_);
        engine_initialized_ = false;
        if (context_initialized_) ma_context_uninit(&context_);
        context_initialized_ = false;
    }

    bool initialized() const noexcept override
    {
        return engine_initialized_;
    }

    clip_load_result load_wav(std::span<const std::byte> encoded) override
    {
        if (clips_.size() >= config_.maximum_clips || next_clip_ == 0) return {.error = runtime_error::resource_limit};
        if (encoded.size() < 12 || std::memcmp(encoded.data(), "RIFF", 4) != 0 ||
            std::memcmp(encoded.data() + 8, "WAVE", 4) != 0)
            return {.error = runtime_error::decode_failed};
        std::uint32_t riff_size{};
        for (unsigned index = 0; index < 4; ++index)
            riff_size |= std::to_integer<std::uint32_t>(encoded[4 + index]) << (index * 8);
        if (riff_size < 4 || static_cast<std::uint64_t>(riff_size) + 8 > encoded.size())
            return {.error = runtime_error::decode_failed};
        ma_decoder decoder{};
        auto decoder_config = ma_decoder_config_init(ma_format_f32, 0, config_.output.sample_rate);
        if (ma_decoder_init_memory(encoded.data(), encoded.size(), &decoder_config, &decoder) != MA_SUCCESS)
            return {.error = runtime_error::decode_failed};
        struct decoder_cleanup
        {
            ma_decoder* value;
            ~decoder_cleanup()
            {
                ma_decoder_uninit(value);
            }
        } cleanup{&decoder};
        ma_uint64 frames{};
        if (ma_decoder_get_length_in_pcm_frames(&decoder, &frames) != MA_SUCCESS || frames == 0 ||
            decoder.outputChannels == 0 || decoder.outputChannels > 2)
            return {.error = runtime_error::decode_failed};
        const std::uint64_t bytes_per_frame = decoder.outputChannels * sizeof(float);
        if (frames > (config_.maximum_decoded_bytes - decoded_bytes_) / bytes_per_frame ||
            frames > std::numeric_limits<std::size_t>::max() / bytes_per_frame)
            return {.error = runtime_error::resource_limit};
        auto value = std::make_unique<decoded_clip>();
        value->samples.resize(static_cast<std::size_t>(frames * decoder.outputChannels));
        ma_uint64 read{};
        const auto result = ma_decoder_read_pcm_frames(&decoder, value->samples.data(), frames, &read);
        if ((result != MA_SUCCESS && result != MA_AT_END) || read != frames ||
            !std::all_of(value->samples.begin(), value->samples.end(),
                         [](float sample) { return std::isfinite(sample); }))
            return {.error = runtime_error::decode_failed};
        value->info = {read, config_.output.sample_rate, decoder.outputChannels};
        value->id = next_clip_++;
        const auto id = value->id;
        clips_.push_back(std::move(value));
        decoded_bytes_ += read * bytes_per_frame;
        return {.clip = id};
    }

    clip_info describe(clip_id id) const noexcept override
    {
        const auto* clip = find_clip(id);
        return clip ? clip->info : clip_info{};
    }

    bool unload(clip_id id) noexcept override
    {
        if (std::any_of(voices_.begin(), voices_.end(), [id](const auto& value) { return value->clip == id; }))
            return false;
        const auto found =
            std::find_if(clips_.begin(), clips_.end(), [id](const auto& value) { return value->id == id; });
        if (found == clips_.end()) return false;
        decoded_bytes_ -= (*found)->samples.size() * sizeof(float);
        clips_.erase(found);
        return true;
    }

    playback_result play(clip_id id, const source_definition& definition, const source_state& state) override
    {
        const auto* clip = find_clip(id);
        if (!clip) return {.error = runtime_error::invalid_clip};
        if (validate(definition) != validation_error::none || definition.bus != master_bus_id ||
            !finite(state.position) || !finite(state.velocity))
            return {.error = runtime_error::invalid_source};
        collect_finished();
        if (voices_.size() >= config_.maximum_sources || next_source_ == 0)
            return {.error = runtime_error::resource_limit};
        auto value = std::make_unique<voice>();
        value->clip = id;
        if (ma_audio_buffer_ref_init(ma_format_f32, clip->info.channels, clip->samples.data(), clip->info.frames,
                                     &value->buffer) != MA_SUCCESS)
            return {.error = runtime_error::backend_operation_failed};
        value->buffer_initialized = true;
        value->buffer.sampleRate = clip->info.sample_rate;
        if (ma_sound_init_from_data_source(&engine_, &value->buffer, 0, nullptr, &value->sound) != MA_SUCCESS)
            return {.error = runtime_error::backend_operation_failed};
        value->sound_initialized = true;
        ma_sound_set_volume(&value->sound, definition.gain);
        ma_sound_set_pitch(&value->sound, definition.pitch);
        ma_sound_set_looping(&value->sound, definition.looping);
        ma_sound_set_spatialization_enabled(&value->sound, definition.spatialized);
        ma_sound_set_attenuation_model(&value->sound, ma_attenuation_model_linear);
        ma_sound_set_min_distance(&value->sound, definition.min_distance);
        ma_sound_set_max_distance(&value->sound, definition.max_distance);
        ma_sound_set_position(&value->sound, state.position[0], state.position[1], state.position[2]);
        ma_sound_set_velocity(&value->sound, state.velocity[0], state.velocity[1], state.velocity[2]);
        if (ma_sound_start(&value->sound) != MA_SUCCESS) return {.error = runtime_error::backend_operation_failed};
        value->id = next_source_++;
        const auto source = value->id;
        voices_.push_back(std::move(value));
        return {.source = source};
    }

    bool stop(source_id id) noexcept override
    {
        const auto found =
            std::find_if(voices_.begin(), voices_.end(), [id](const auto& value) { return value->id == id; });
        if (found == voices_.end()) return false;
        voices_.erase(found);
        return true;
    }

    void stop_all() noexcept override
    {
        voices_.clear();
    }

    bool playing(source_id id) const noexcept override
    {
        const auto* value = find_voice(id);
        return value && ma_sound_is_playing(&value->sound) && !ma_sound_at_end(&value->sound);
    }

    void collect_finished() noexcept override
    {
        std::erase_if(voices_, [](const auto& value) { return ma_sound_at_end(&value->sound) != MA_FALSE; });
    }

    bool set_listener(const listener_state& listener) noexcept override
    {
        if (validate(listener) != validation_error::none) return false;
        ma_engine_listener_set_position(&engine_, 0, listener.position[0], listener.position[1], listener.position[2]);
        ma_engine_listener_set_direction(&engine_, 0, listener.forward[0], listener.forward[1], listener.forward[2]);
        ma_engine_listener_set_world_up(&engine_, 0, listener.up[0], listener.up[1], listener.up[2]);
        ma_engine_listener_set_velocity(&engine_, 0, listener.velocity[0], listener.velocity[1], listener.velocity[2]);
        return true;
    }

    bool set_source(source_id id, const source_state& state) noexcept override
    {
        auto* value = find_voice(id);
        if (!value || !finite(state.position) || !finite(state.velocity)) return false;
        ma_sound_set_position(&value->sound, state.position[0], state.position[1], state.position[2]);
        ma_sound_set_velocity(&value->sound, state.velocity[0], state.velocity[1], state.velocity[2]);
        return true;
    }

    bool mix(std::span<float> samples) noexcept override
    {
        if (config_.device != device_mode::offline || samples.size() % config_.output.channel_count != 0) return false;
        return read_frames(samples.data(), samples.size() / config_.output.channel_count, false);
    }

    runtime_statistics statistics() const noexcept override
    {
        return {clips_.size(),
                voices_.size(),
                decoded_bytes_,
                mixed_frames_.load(std::memory_order_relaxed),
                non_silent_samples_.load(std::memory_order_relaxed),
                device_non_silent_samples_.load(std::memory_order_relaxed)};
    }

private:
    static void callback(ma_device* device, void* output, const void*, ma_uint32 frame_count) noexcept
    {
        if (!device || !output) return;
        auto& owner = *static_cast<miniaudio_backend*>(device->pUserData);
        // Fixed stack scratch; no source loading, heap growth, locks or logging here.
        std::array<float, 256 * 32> scratch{};
        auto* destination = static_cast<std::byte*>(output);
        while (frame_count != 0)
        {
            const auto count = std::min(frame_count, ma_uint32{256});
            if (!owner.read_frames(scratch.data(), count, true))
                std::fill_n(scratch.data(), count * device->playback.channels, 0.0F);
            ma_convert_pcm_frames_format(destination, device->playback.format, scratch.data(), ma_format_f32, count,
                                         device->playback.channels, ma_dither_mode_none);
            destination += count * ma_get_bytes_per_frame(device->playback.format, device->playback.channels);
            frame_count -= count;
        }
    }

    bool read_frames(float* samples, ma_uint64 frames, bool device) noexcept
    {
        if (frames == 0) return true;
        ma_uint64 read{};
        if (ma_engine_read_pcm_frames(&engine_, samples, frames, &read) != MA_SUCCESS || read > frames) return false;
        // An empty graph may successfully produce fewer frames. The caller still
        // owns a complete output block, whose remainder represents silence.
        std::fill(samples + read * config_.output.channel_count, samples + frames * config_.output.channel_count, 0.0F);
        std::uint64_t non_silent{};
        for (ma_uint64 index = 0; index < frames * config_.output.channel_count; ++index)
        {
            // Protect the output if finite inputs still overflow during mixing.
            if (!std::isfinite(samples[index])) samples[index] = 0.0F;
            samples[index] = std::clamp(samples[index], -1.0F, 1.0F);
            non_silent += std::abs(samples[index]) > 0.000001F;
        }
        mixed_frames_.fetch_add(frames, std::memory_order_relaxed);
        non_silent_samples_.fetch_add(non_silent, std::memory_order_relaxed);
        if (device) device_non_silent_samples_.fetch_add(non_silent, std::memory_order_relaxed);
        return true;
    }

    const decoded_clip* find_clip(clip_id id) const noexcept
    {
        const auto found =
            std::find_if(clips_.begin(), clips_.end(), [id](const auto& value) { return value->id == id; });
        return found == clips_.end() ? nullptr : found->get();
    }
    voice* find_voice(source_id id) const noexcept
    {
        const auto found =
            std::find_if(voices_.begin(), voices_.end(), [id](const auto& value) { return value->id == id; });
        return found == voices_.end() ? nullptr : found->get();
    }

    const miniaudio_device_api device_api_;
    runtime_config config_{};
    ma_engine engine_{};
    ma_context context_{};
    ma_device device_{};
    bool engine_initialized_{}, context_initialized_{}, device_initialized_{}, device_started_{};
    std::vector<std::unique_ptr<decoded_clip>> clips_;
    std::vector<std::unique_ptr<voice>> voices_;
    clip_id next_clip_{1};
    source_id next_source_{1};
    std::uint64_t decoded_bytes_{};
    std::atomic<std::uint64_t> mixed_frames_{}, non_silent_samples_{}, device_non_silent_samples_{};
};

} // namespace

std::unique_ptr<audio_backend> create_miniaudio_backend(miniaudio_device_api device_api)
{
    if (!device_api.context_init || !device_api.device_init || !device_api.device_start) return {};
    return std::make_unique<miniaudio_backend>(device_api);
}

std::unique_ptr<audio_backend> create_audio_backend(backend_type backend)
{
    switch (backend)
    {
        case backend_type::miniaudio:
            return create_miniaudio_backend();
    }
    return {};
}

} // namespace arc::audio::detail
