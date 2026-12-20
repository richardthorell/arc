#pragma once

#include <arc/math/math.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace arc::render
{
struct ui_rect
{
    float x{}, y{}, width{}, height{};
};

/** Immutable, straight-alpha RGBA8 UI image. RGB is display-referred (not scene-lit).
 * Publish once as shared_ptr<const ui_image>; replace the object to change pixels.
 * Backends retain its GPU allocation while referenced by submitted batches. */
struct ui_image
{
    std::uint32_t width{}, height{};
    std::vector<std::byte> pixels;
    [[nodiscard]] bool valid() const noexcept;
};

struct ui_vertex
{
    math::vector2f position{};
    math::vector2f uv{};
    math::vector4f color{1, 1, 1, 1};
};

struct ui_batch
{
    std::shared_ptr<const ui_image> image; // null draws solid color
    std::uint32_t first_vertex{}, vertex_count{};
};

/** Ordered triangle stream. Only adjacent equal images merge; no transparency reordering.
 * Coordinates are top-left, +Y down. Clip and layout coordinates use the same units. */
class ui_draw_list
{
public:
    void clear() noexcept;
    void push_clip(ui_rect rect);
    void pop_clip() noexcept;
    void quad(ui_rect rect, math::vector4f color, std::shared_ptr<const ui_image> image = {},
              ui_rect uv = {0, 0, 1, 1});
    /** Append a local list into output pixel coordinates. Translation follows scaling. */
    void append(const ui_draw_list& source, float scale = 1, math::vector2f offset = {});
    [[nodiscard]] const std::vector<ui_vertex>& vertices() const noexcept
    {
        return vertices_;
    }
    [[nodiscard]] const std::vector<ui_batch>& batches() const noexcept
    {
        return batches_;
    }

private:
    void add_batch(std::shared_ptr<const ui_image> image, std::uint32_t first, std::uint32_t count);
    std::vector<ui_vertex> vertices_;
    std::vector<ui_batch> batches_;
    std::vector<ui_rect> clips_;
};

struct font_glyph
{
    char32_t codepoint{};
    ui_rect uv{};
    ui_rect bounds{}; // relative to baseline, +Y down
    float advance{};
};

/** A fixed-size raster atlas. Build at the target pixel size/DPI for crisp text.
 * Basic left-to-right Unicode mapping, newline and fallback; no script shaping or bidi. */
struct font_atlas
{
    std::shared_ptr<const ui_image> image;
    std::vector<font_glyph> glyphs; // sorted by codepoint
    float line_height{};
    [[nodiscard]] const font_glyph* find(char32_t codepoint) const noexcept;
    void draw(ui_draw_list& list, std::u32string_view text, math::vector2f baseline,
              math::vector4f color = {1, 1, 1, 1}, float scale = 1) const;
};

struct [[nodiscard]] font_atlas_result
{
    font_atlas atlas;
    std::string error;
    explicit operator bool() const noexcept
    {
        return error.empty() && atlas.image != nullptr;
    }
};

/** Rasterize caller-owned font bytes using FreeType. No borrowed bytes survive the call.
 * Requests are bounded (1..256 pixel height, <=4096 glyphs, <=4096 atlas edge).
 * Missing characters use '?' when available. Font licensing is the caller's responsibility. */
[[nodiscard]] font_atlas_result rasterize_font(std::span<const std::byte> bytes, std::u32string_view codepoints,
                                               std::uint32_t pixel_height);
} // namespace arc::render
