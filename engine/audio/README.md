# ARC audio

`ARC::audio` exposes `<arc/audio/audio.h>` and keeps miniaudio types private.
One `audio_runtime` owns its device, decoded clips and source voices. The project
or runtime service owns that object and must stop it before its scene/session is
discarded. Control calls belong to one owner thread; the device callback only
mixes already decoded memory and updates counters.

```cpp
arc::audio::audio_runtime audio;
const auto status = audio.initialize();
if (status == arc::audio::runtime_error::none)
{
    const auto clip = audio.load_wav(packaged_wav_bytes);
    const auto voice = audio.play(clip.clip, {.gain = 0.2F, .spatialized = true},
                                  {.position = {3, 0, -2}});
    // On the owner thread each frame: audio.collect_finished();
    // Before scene replacement: audio.stop_all(); audio.shutdown();
}
```

The PCM audio cooker validates mono/stereo WAV assets, retains their GUID through
the package manifest and emits schema `artifact_schemas::audio_clip`, version 1,
artifact name `audio`. `runtime_content_service::read_active_artifact` provides
the bytes without needing source directories. `load_wav` synchronously decodes
into owned float PCM at the configured mixer rate; encoded storage may then be
released. Source instances share that immutable PCM with independent cursors.
Clips cannot unload while retained by a voice. Finished voices are reclaimed by
`collect_finished`, or before another `play` call. `stop` removes a voice
immediately. IDs are local to their runtime and are not reused after shutdown
and reinitialization of the same object.

The default limits are 32 clips, 64 simultaneous sources and 64 MiB of decoded
PCM. Capacity exhaustion returns an error without replacing a live voice.
Spatial playback supports one listener, position/velocity, linear attenuation,
gain, pitch and looping. Only the master bus is implemented; other bus IDs are
rejected. This slice does not implement streaming, compressed-file cooking,
sound descriptor cooking, DSP graphs, occlusion or device hot-plug recovery.

`device_mode::offline` initializes the same decoder/mixer without a device or
callback thread. `mix` fills interleaved float samples in caller storage and is
valid only in that mode. It allows deterministic tests of decoded output,
channel direction, attenuation, duration and lifetime without audio hardware.
`null_output` remains available for callback/lifecycle smoke testing. A default
device failure is returned explicitly, including miniaudio's null-backend
fallback; projects choose whether to continue silent or initialize offline mode.

Statistics distinguish mixed samples from samples submitted to a device
callback. Nonzero device samples establish callback delivery, not acoustic
output from speakers. `arc-audio-playback-tests` exercises deterministic mixer
behavior and bounded/stale-handle cleanup; packaged acceptance additionally
plays a short original tone from the P-key project event and reports callback
delivery when a physical output device is available.

`arc-audio-device-failure-tests` injects context, device-open and device-start
failures through a private, per-backend startup function table. It also checks
rejection of an implicit null-backend fallback, resource cleanup and explicit
offline recovery with the real decoder/mixer. These tests use only the null
backend; they do not disable host devices or establish physical hot-plug behavior.
