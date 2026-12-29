#pragma once

#include <arc/assets/cook.h>

namespace arc::assets
{

// Version 1 packages validated mono/stereo PCM WAV. Decoding is performed at
// activation on the control thread, never by the audio device callback.
class audio_clip_cook_processor final : public asset_cook_processor
{
public:
    audio_clip_cook_processor();
    [[nodiscard]] const asset_cook_processor_descriptor& descriptor() const noexcept override;
    [[nodiscard]] std::string toolchain_fingerprint() const override;
    [[nodiscard]] asset_cook_result cook(const asset_cook_context& context) override;

private:
    asset_cook_processor_descriptor descriptor_;
};

} // namespace arc::assets
