#pragma once

#include <arc/assets/assets.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace offline_fixture
{
inline constexpr arc::assets::asset_guid audio_clip_guid{0xa0d10ff100000001ull, 1};

// Original, short low-amplitude tone; no external audio file or license needed.
inline void author_audio_fixture(const std::filesystem::path& content)
{
    constexpr unsigned frames = 3840;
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
    number(36 + frames * 2, 4);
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
    number(frames * 2, 4);
    for (unsigned frame = 0; frame < frames; ++frame)
    {
        const double envelope = std::sin(std::numbers::pi * frame / (frames - 1));
        const auto sample =
            static_cast<std::int16_t>(4096 * envelope * std::sin(2 * std::numbers::pi * 660 * frame / 48000));
        number(static_cast<std::uint16_t>(sample), 2);
    }
    const auto path = content / "Audio" / "Trigger.wav";
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    output.close();
    if (!output) throw std::runtime_error("Cannot author fixture audio clip");
    const auto saved = arc::assets::save_asset_metadata(arc::assets::metadata_path_for(path),
                                                        {.guid = audio_clip_guid,
                                                         .type = arc::assets::asset_types::audio_clip,
                                                         .importer = arc::assets::importer_ids::audio,
                                                         .title = "Offline trigger tone"});
    if (!saved) throw std::runtime_error(saved.error().message);
}
} // namespace offline_fixture
