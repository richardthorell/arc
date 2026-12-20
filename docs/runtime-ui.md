# Runtime UI drawing

Include `<arc/render/ui.h>` for drawing and fonts, and
`<arc/scene/ui_canvas.h>` to submit a canvas through normal scene extraction.
These APIs are available from the installed SDK and run without Electron.
Canvas extraction currently requires a valid active scene camera, including
for canvases that only contain screen-space drawing.

ARC uses **FreeType 2.14.3**, pinned in `third_party/freetype`, to rasterize
project-supplied font bytes. ARC builds the atlas, clips and batches quads,
and draws them through the backend. Vulkan composites UI after scene lighting,
tone mapping and the output transform. UI does not write depth or object IDs.
FreeType headers and types do not appear in the public API.

```cpp
auto font = arc::render::rasterize_font(font_bytes, U"Health: 0123456789?", 24);
if (!font) return; // Report font.error through the project's error UI/log.

auto entity = world.create();
auto& canvas = world.emplace<arc::scene::ui_canvas_component>(entity);
canvas.draws.quad({16, 16, 220, 64}, {0.05f, 0.05f, 0.05f, 0.9f});
canvas.draws.push_clip({24, 24, 200, 48});
font.atlas.draw(canvas.draws, U"Health: 63", {24, 54});
canvas.draws.pop_clip();
```

The project owns font selection, font-file licensing, loading, glyph repertoire,
and updates to text and layout. Font bytes are consumed during atlas creation;
the atlas has no borrowed font-file storage. Rasterization is setup work, not a
per-frame operation. Reuse the atlas across labels. For crisp scalable fonts,
rasterize at the intended physical pixel height; enlarging a bitmap atlas is
supported but magnifies its existing coverage.

Text accepts Unicode scalar values in `std::u32string_view`, draws left to right,
and supports newline and `?` fallback. This first API does **not** implement
kerning, HarfBuzz shaping, bidirectional layout, fallback-font chains, color
emoji, wrapping or editable text. A font without the requested size or Unicode
mapping returns an error. Requests are limited to 4096 characters, pixel heights
1–256, and an atlas no larger than 4096 pixels per edge. The fixed atlas does
not grow dynamically when new characters appear.

`ui_draw_list` stores ordered, straight-alpha textured or solid quads. A null
image is a solid color. Images are immutable RGBA8 objects published through
`shared_ptr<const ui_image>`; replace the object to change pixels. RGB values
are display-referred, matching the output surface, and alpha is linear coverage.
Nested clips intersect and adjust geometry and UVs together. Only adjacent
primitives using the same image merge, preserving painter order even across
different clips. `clear()` retains vertex capacity and releases image references.

Canvas coordinates start at the top left, with +Y downward. `scale` converts
local logical pixels to output pixels; `offset` is an output-pixel translation
applied afterwards. The project chooses DPI policy. Higher `layer` values draw
later, with entity index breaking ties. Canvas data is transient runtime state,
not a scene-persisted widget description.

UI positions remain in output pixels when render scale changes. The current
Vulkan output attachment shares the scene render extent, so lowering render
scale also lowers UI raster resolution before presentation scaling.

For a world label, set `world_anchor` to a live entity with a transform and set
`world_offset` in world units. Scene extraction projects that position using the
active unjittered camera, then applies the canvas pixel offset. Inactive, stale,
behind-camera or offscreen anchors hide the canvas. Labels are always overlays;
scene-depth occlusion is not provided. Camera movement, hierarchy changes and
viewport resizing are reflected on the next extraction.

Vulkan retains one uploaded image per referenced image object, uses a fenced
vertex buffer per frame slot, and defers retired texture/descriptor destruction
until submitted frames have completed. This path uses ordinary sampled RGBA8
textures and alpha blending, without bindless or mesh-shader requirements.
`render_backend_frame_profile::ui` reports actual draw calls, vertices, resident
images and failures. Backends that do not implement this stream render no UI;
Vulkan is the only implemented backend.

FreeType can be supplied by the system with `ARC_USE_SYSTEM_FREETYPE=ON`.
Otherwise CMake fetches the pinned static library with optional external codec
and shaping dependencies disabled. SDK runtime output automatically includes
`Notices/FreeType.txt` in packaged clients. Projects may add their own font
notices with `arc_register_runtime_output(... NOTICES <absolute-files> ...)`.
The runtime-build inventory hashes these notices alongside binaries; packaging
rejects missing or changed files.

Validation uses deterministic glyph and clip tests, scene extraction tests, and
the external offline fixture. Its small original BDF font is embedded in project
code so the relocated client has no OS font or filesystem dependency. GPU checks
inspect text, icons, clip boundaries, ordering, 1×/2× scale, 64 repeated labels
in five total UI draws, and a world label through movement, twelve restarts and
resize. Widget layout, input handling and pause menus remain UI-2.
