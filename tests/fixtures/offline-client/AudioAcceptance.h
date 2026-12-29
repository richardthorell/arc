#pragma once

#include "AudioFixtureAsset.h"
#include <arc/audio/audio.h>
#include <arc/framework/runtime_world.h>
#include <arc/project/runtime_content_service.h>

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace offline_fixture
{
inline void verify_audio_mix(std::span<const std::byte> bytes)
{
    using namespace arc::audio;
    audio_runtime mixer;
    if (mixer.initialize({.device = device_mode::offline}) != runtime_error::none || !mixer.set_listener({}))
        throw std::runtime_error("Offline audio mixer could not initialize");
    const auto clip = mixer.load_wav(bytes);
    if (clip.error != runtime_error::none || mixer.describe(clip.clip).frames != 3840)
        throw std::runtime_error("Packaged audio clip did not decode its expected 80 ms duration");
    const source_definition spatial{.gain = 0.2F, .spatialized = true, .max_distance = 20};
    std::vector<float> samples(4800 * 2);
    const auto channel_energy = [&](const std::vector<float>& output)
    {
        std::array<double, 2> energy{};
        for (std::size_t index = 0; index < output.size(); ++index)
        {
            if (!std::isfinite(output[index])) throw std::runtime_error("Audio emitted a non-finite sample");
            energy[index % 2] += static_cast<double>(output[index]) * output[index];
        }
        return energy;
    };
    const auto left = mixer.play(clip.clip, spatial, {.position = {-3, 0, 0}});
    if (!left.source || !mixer.mix(samples)) throw std::runtime_error("Decoded left source did not mix");
    const auto left_energy = channel_energy(samples);
    if (mixer.playing(left.source) || left_energy[0] <= left_energy[1] * 1.5 || left_energy[0] < 0.0001)
        throw std::runtime_error("Spatial left output or one-shot timing is wrong");
    mixer.collect_finished();
    const auto right = mixer.play(clip.clip, spatial, {.position = {3, 0, 0}});
    if (!right.source || !mixer.mix(samples)) throw std::runtime_error("Decoded right source did not mix");
    const auto right_energy = channel_energy(samples);
    if (mixer.playing(right.source) || right_energy[1] <= right_energy[0] * 1.5 || right_energy[1] < 0.0001)
        throw std::runtime_error("Spatial right output or repeated playback is wrong");
    mixer.collect_finished();
    if (mixer.statistics().sources != 0 || !mixer.unload(clip.clip) || mixer.statistics().decoded_bytes != 0 ||
        mixer.statistics().device_non_silent_samples != 0)
        throw std::runtime_error("Offline audio cleanup or device accounting failed");
    std::cout << "ARC offline audio decoded spatial output verified left=" << left_energy[0]
              << " right=" << right_energy[1] << " frames=3840\n";
}

// The game owns this session; world stop releases all sources before the scene
// is replaced. P is the same routed project event used by the particle fixture.
inline bool install_audio_acceptance(arc::framework::runtime_world& world, bool device_output = false)
{
    using namespace arc;
    struct session
    {
        audio::audio_runtime audio;
        audio::clip_id clip{};
        unsigned events{};
        bool output{}, first_tick{true};
        std::array<float, 800 * 2> scratch{};
    };
    auto value = std::make_shared<session>();
    world.on_stop(
        [value]
        {
            // Stop is synchronous with the callback before releasing source storage.
            const auto before = value->audio.statistics();
            value->audio.shutdown();
            const auto after = value->audio.statistics();
            std::cout << "ARC offline audio stopped events=" << value->events << " device=" << value->output
                      << " deviceSamples=" << before.device_non_silent_samples
                      << " samples=" << before.non_silent_samples
                      << " clean=" << (!value->audio.initialized() && after.sources == 0 && after.clips == 0) << '\n';
        });
    return world.systems().add(
        {.name = "offline.audio.events",
         .phase = ecs::system_phase::gameplay_commands,
         .exclusive_world_access = true,
         .execute = [value, device_output](ecs::system_context& context)
         {
             if (value->first_tick)
             {
                 // Register before world.start() freezes systems; content services
                 // become available when the initialized world first executes.
                 auto* content = context.service<project::runtime_content_service>(project::runtime_content_service_id);
                 if (!content) throw std::runtime_error("Audio fixture cannot access packaged content");
                 const auto bytes = content->read_active_artifact(audio_clip_guid, assets::asset_types::audio_clip,
                                                                  assets::artifact_schemas::audio_clip, "audio");
                 if (!bytes) throw std::runtime_error(bytes.error().message);
                 verify_audio_mix(bytes.value());
                 value->output = device_output;
                 auto error = value->audio.initialize(
                     {.device = device_output ? audio::device_mode::default_output : audio::device_mode::offline});
                 if (error != audio::runtime_error::none && device_output)
                 {
                     std::cout << "ARC offline audio device unavailable error=" << static_cast<unsigned>(error)
                               << " fallback=offline\n";
                     value->output = false;
                     error = value->audio.initialize({.device = audio::device_mode::offline});
                 }
                 if (error != audio::runtime_error::none || !value->audio.set_listener({}))
                     throw std::runtime_error("Audio fallback failed to initialize");
                 const auto loaded = value->audio.load_wav(bytes.value());
                 if (loaded.error != audio::runtime_error::none)
                     throw std::runtime_error("Audio event clip failed to decode");
                 value->clip = loaded.clip;
             }
             unsigned triggers = value->first_tick && !device_output ? 1 : 0;
             value->first_tick = false;
             for (const auto& command : context.input().commands)
                 if (command.kind == ecs::simulation_input_kind::key &&
                     command.action == ecs::simulation_input_action::pressed && command.code == 80 && !command.repeat)
                     ++triggers;
             for (unsigned index = 0; index < triggers; ++index)
             {
                 const float x = value->events % 2 == 0 ? -3.0F : 3.0F;
                 const auto played = value->audio.play(
                     value->clip, {.gain = 0.2F, .spatialized = true, .max_distance = 20}, {.position = {x, 0, 0}});
                 if (played.error != audio::runtime_error::none)
                     throw std::runtime_error("Project event could not start spatial playback");
                 ++value->events;
                 std::cout << "ARC offline audio event " << value->events << " source=" << played.source << '\n';
             }
             if (!value->output && !value->audio.mix(value->scratch))
                 throw std::runtime_error("No-device event mixer failed");
             value->audio.collect_finished();
         }});
}
} // namespace offline_fixture
