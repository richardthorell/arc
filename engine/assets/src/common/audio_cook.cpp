#include <arc/assets/audio_cook.h>
#include <arc/assets/audio.h>

namespace arc::assets
{

audio_clip_cook_processor::audio_clip_cook_processor()
{
    descriptor_ = {.id = cook_processor_ids::audio,
                   .name = "ARC PCM audio clip",
                   .schema = artifact_schemas::audio_clip,
                   .input_types = {asset_types::audio_clip}};
}

const asset_cook_processor_descriptor& audio_clip_cook_processor::descriptor() const noexcept
{
    return descriptor_;
}

std::string audio_clip_cook_processor::toolchain_fingerprint() const
{
    return "arc.pcm-audio/1";
}

asset_cook_result audio_clip_cook_processor::cook(const asset_cook_context& context)
{
    const auto failure = [&](asset_error_code code, std::string message)
    {
        return asset_cook_result{.error = {.code = code,
                                           .guid = context.asset.guid,
                                           .path = context.source.source_path,
                                           .message = std::move(message)}};
    };
    if (context.cancellation.stop_requested())
        return failure(asset_error_code::cancelled, "Audio clip cooking was cancelled");
    if (context.asset.type != asset_types::audio_clip)
        return failure(asset_error_code::import_failed, "Audio clip cooker received the wrong asset type");
    const auto parsed = parse_wav(context.source.bytes);
    if (!parsed.succeeded()) return failure(asset_error_code::import_failed, parsed.message);
    std::uint32_t riff_size{};
    for (unsigned index = 0; index < 4; ++index)
        riff_size |= std::to_integer<std::uint32_t>(context.source.bytes[4 + index]) << (index * 8);
    if (riff_size < 4 || static_cast<std::uint64_t>(riff_size) + 8 > context.source.bytes.size())
        return failure(asset_error_code::import_failed, "Audio clip RIFF length exceeds its source bytes");
    if (parsed.info.channels > 2 || parsed.info.sample_rate < 8000 || parsed.info.sample_rate > 384000 ||
        parsed.info.frame_count == 0 || context.source.bytes.size() > 64 * 1024 * 1024)
        return failure(asset_error_code::import_failed,
                       "Audio clips require nonempty mono/stereo WAV, 8-384 kHz and at most 64 MiB");
    return {.artifacts = {{.name = "audio",
                           .extension = ".wav",
                           .schema = descriptor_.schema,
                           .schema_version = descriptor_.schema_version,
                           .bytes = context.source.bytes}}};
}

} // namespace arc::assets
