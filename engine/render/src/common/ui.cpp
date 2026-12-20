#include <arc/render/ui.h>

#include <ft2build.h>
#include FT_FREETYPE_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace arc::render
{
namespace
{
bool valid_rect(ui_rect r)
{
    return std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.width) && std::isfinite(r.height) &&
           std::isfinite(r.x + r.width) && std::isfinite(r.y + r.height) && r.width > 0 && r.height > 0;
}
ui_rect intersect(ui_rect a, ui_rect b)
{
    const float x = std::max(a.x, b.x), y = std::max(a.y, b.y);
    return {x, y, std::max(0.0f, std::min(a.x + a.width, b.x + b.width) - x),
            std::max(0.0f, std::min(a.y + a.height, b.y + b.height) - y)};
}
} // namespace

bool ui_image::valid() const noexcept
{
    return width > 0 && height > 0 && width <= 4096 && height <= 4096 &&
           pixels.size() == static_cast<std::size_t>(width) * height * 4;
}

void ui_draw_list::clear() noexcept
{
    vertices_.clear();
    batches_.clear();
    clips_.clear();
}
void ui_draw_list::push_clip(ui_rect rect)
{
    if (!valid_rect(rect)) rect = {};
    clips_.push_back(clips_.empty() ? rect : intersect(clips_.back(), rect));
}
void ui_draw_list::pop_clip() noexcept
{
    if (!clips_.empty()) clips_.pop_back();
}
void ui_draw_list::add_batch(std::shared_ptr<const ui_image> image, std::uint32_t first, std::uint32_t count)
{
    if (!batches_.empty() && batches_.back().image == image &&
        batches_.back().first_vertex + batches_.back().vertex_count == first)
        batches_.back().vertex_count += count;
    else
        batches_.push_back({std::move(image), first, count});
}
void ui_draw_list::quad(ui_rect rect, math::vector4f color, std::shared_ptr<const ui_image> image, ui_rect uv)
{
    if (!valid_rect(rect) || !valid_rect(uv) || (image && !image->valid()) || !std::isfinite(color[0]) ||
        !std::isfinite(color[1]) || !std::isfinite(color[2]) || !std::isfinite(color[3]) || color[3] <= 0 ||
        vertices_.size() > std::numeric_limits<std::uint32_t>::max() - 6u)
        return;
    const auto clipped = clips_.empty() ? rect : intersect(rect, clips_.back());
    if (!valid_rect(clipped)) return;
    const float u0 = uv.x + (clipped.x - rect.x) / rect.width * uv.width;
    const float v0 = uv.y + (clipped.y - rect.y) / rect.height * uv.height;
    const float u1 = u0 + clipped.width / rect.width * uv.width;
    const float v1 = v0 + clipped.height / rect.height * uv.height;
    const ui_vertex a{{clipped.x, clipped.y}, {u0, v0}, color};
    const ui_vertex b{{clipped.x + clipped.width, clipped.y}, {u1, v0}, color};
    const ui_vertex c{{clipped.x + clipped.width, clipped.y + clipped.height}, {u1, v1}, color};
    const ui_vertex d{{clipped.x, clipped.y + clipped.height}, {u0, v1}, color};
    const auto first = static_cast<std::uint32_t>(vertices_.size());
    vertices_.insert(vertices_.end(), {a, b, c, a, c, d});
    add_batch(std::move(image), first, 6);
}
void ui_draw_list::append(const ui_draw_list& source, float scale, math::vector2f offset)
{
    if (&source == this || !std::isfinite(scale) || scale <= 0 || !std::isfinite(offset[0]) ||
        !std::isfinite(offset[1]) ||
        source.vertices_.size() > std::numeric_limits<std::uint32_t>::max() - vertices_.size())
        return;
    // Lists contain clipped axis-aligned quads. Reapply the destination clip after transformation.
    for (const auto& batch : source.batches_)
        for (std::uint32_t i = batch.first_vertex; i < batch.first_vertex + batch.vertex_count; i += 6)
        {
            const auto& a = source.vertices_[i];
            const auto& c = source.vertices_[i + 2];
            quad({a.position[0] * scale + offset[0], a.position[1] * scale + offset[1],
                  (c.position[0] - a.position[0]) * scale, (c.position[1] - a.position[1]) * scale},
                 a.color, batch.image, {a.uv[0], a.uv[1], c.uv[0] - a.uv[0], c.uv[1] - a.uv[1]});
        }
}

const font_glyph* font_atlas::find(char32_t codepoint) const noexcept
{
    const auto it = std::lower_bound(glyphs.begin(), glyphs.end(), codepoint,
                                     [](const font_glyph& glyph, char32_t cp) { return glyph.codepoint < cp; });
    return it != glyphs.end() && it->codepoint == codepoint ? &*it : nullptr;
}
void font_atlas::draw(ui_draw_list& list, std::u32string_view text, math::vector2f baseline, math::vector4f color,
                      float scale) const
{
    if (!image || !std::isfinite(scale) || scale <= 0) return;
    auto pen = baseline;
    for (const auto cp : text)
    {
        if (cp == U'\n')
        {
            pen[0] = baseline[0];
            pen[1] += line_height * scale;
            continue;
        }
        const auto* glyph = find(cp);
        if (!glyph) glyph = find(U'?');
        if (!glyph) continue;
        list.quad({pen[0] + glyph->bounds.x * scale, pen[1] + glyph->bounds.y * scale, glyph->bounds.width * scale,
                   glyph->bounds.height * scale},
                  color, image, glyph->uv);
        pen[0] += glyph->advance * scale;
    }
}

font_atlas_result rasterize_font(std::span<const std::byte> bytes, std::u32string_view codepoints,
                                 std::uint32_t pixel_height)
{
    const auto fail = [](std::string message) { return font_atlas_result{{}, std::move(message)}; };
    if (bytes.empty() || bytes.size() > static_cast<std::size_t>(std::numeric_limits<FT_Long>::max()) ||
        codepoints.empty() || codepoints.size() > 4096 || pixel_height == 0 || pixel_height > 256)
        return fail("Invalid font bytes, character count or pixel height");
    FT_Library raw_library{};
    if (FT_Init_FreeType(&raw_library)) return fail("FreeType initialization failed");
    const std::unique_ptr<FT_LibraryRec_, decltype(&FT_Done_FreeType)> library(raw_library, FT_Done_FreeType);
    FT_Face raw_face{};
    if (FT_New_Memory_Face(library.get(), reinterpret_cast<const FT_Byte*>(bytes.data()),
                           static_cast<FT_Long>(bytes.size()), 0, &raw_face))
        return fail("FreeType could not open font");
    const std::unique_ptr<FT_FaceRec_, decltype(&FT_Done_Face)> face(raw_face, FT_Done_Face);
    if (FT_Select_Charmap(face.get(), FT_ENCODING_UNICODE) || FT_Set_Pixel_Sizes(face.get(), 0, pixel_height))
        return fail("Font has no Unicode mapping or requested size");
    std::u32string characters(codepoints);
    characters.push_back(U'?');
    std::sort(characters.begin(), characters.end());
    characters.erase(std::unique(characters.begin(), characters.end()), characters.end());
    font_atlas_result result;
    auto image = std::make_shared<ui_image>();
    image->width = 1024;
    std::uint32_t x = 1, y = 1, row_height = 0;
    result.atlas.line_height = static_cast<float>(face->size->metrics.height) / 64.0f;
    for (const auto cp : characters)
    {
        if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return fail("Invalid Unicode codepoint");
        const auto index = FT_Get_Char_Index(face.get(), static_cast<FT_ULong>(cp));
        if (!index) continue;
        if (FT_Load_Glyph(face.get(), index, FT_LOAD_RENDER | FT_LOAD_TARGET_NORMAL))
            return fail("FreeType could not rasterize glyph");
        const auto& slot = *face->glyph;
        const auto& bitmap = slot.bitmap;
        if (bitmap.width > 512 || bitmap.rows > 512) return fail("Font glyph exceeds atlas limits");
        if (x + bitmap.width + 1 > image->width)
        {
            x = 1;
            y += row_height + 1;
            row_height = 0;
        }
        if (y + bitmap.rows + 1 > 4096) return fail("Font atlas exceeds 4096 pixels");
        row_height = std::max(row_height, bitmap.rows);
        image->pixels.resize(static_cast<std::size_t>(y + row_height + 1) * image->width * 4, std::byte{});
        if (bitmap.width && bitmap.rows && bitmap.pixel_mode != FT_PIXEL_MODE_GRAY &&
            bitmap.pixel_mode != FT_PIXEL_MODE_MONO)
            return fail("Font bitmap format is unsupported");
        for (std::uint32_t row = 0; row < bitmap.rows; ++row)
        {
            const auto* src = bitmap.buffer + (bitmap.pitch >= 0 ? row : bitmap.rows - 1 - row) *
                                                  static_cast<std::size_t>(std::abs(bitmap.pitch));
            for (std::uint32_t col = 0; col < bitmap.width; ++col)
            {
                const auto alpha = bitmap.pixel_mode == FT_PIXEL_MODE_MONO
                                       ? ((src[col / 8] & (0x80u >> (col % 8))) ? 255u : 0u)
                                       : static_cast<unsigned>(src[col]);
                const auto dest = (static_cast<std::size_t>(y + row) * image->width + x + col) * 4;
                image->pixels[dest] = image->pixels[dest + 1] = image->pixels[dest + 2] = std::byte{255};
                image->pixels[dest + 3] = static_cast<std::byte>(alpha);
            }
        }
        result.atlas.glyphs.push_back({cp,
                                       {static_cast<float>(x), static_cast<float>(y), static_cast<float>(bitmap.width),
                                        static_cast<float>(bitmap.rows)},
                                       {static_cast<float>(slot.bitmap_left), -static_cast<float>(slot.bitmap_top),
                                        static_cast<float>(bitmap.width), static_cast<float>(bitmap.rows)},
                                       static_cast<float>(slot.advance.x) / 64.0f});
        x += bitmap.width + 1;
    }
    if (result.atlas.glyphs.empty()) return fail("No requested characters exist in font");
    image->height = std::bit_ceil(y + row_height + 1);
    image->pixels.resize(static_cast<std::size_t>(image->width) * image->height * 4, std::byte{});
    // White transparent padding avoids dark fringes with straight-alpha filtering.
    for (std::size_t pixel = 0; pixel < image->pixels.size(); pixel += 4)
        image->pixels[pixel] = image->pixels[pixel + 1] = image->pixels[pixel + 2] = std::byte{255};
    for (auto& glyph : result.atlas.glyphs)
    {
        glyph.uv.x /= static_cast<float>(image->width);
        glyph.uv.width /= static_cast<float>(image->width);
        glyph.uv.y /= static_cast<float>(image->height);
        glyph.uv.height /= static_cast<float>(image->height);
    }
    result.atlas.image = std::move(image);
    return result;
}
} // namespace arc::render
