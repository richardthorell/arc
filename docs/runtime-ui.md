# Runtime UI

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
in five UI draws, and a world label through movement, twelve restarts and
resize. The interactive HUD below adds two draws while sharing the same atlas.

## Layout and interaction

Link `ARC::UI` and include `<arc/ui/ui.h>`. `ui::layout(parent, anchors, scale)`
returns a physical-pixel rectangle. Anchor fractions refer to the parent;
offsets and size adjustments use logical units multiplied by scale. Equal
minimum/maximum anchors pin a fixed-size panel; different anchors stretch it.
For example, `{{1,1}, {1,1}, {-110,-60,100,50}}` places a 100-by-50 panel ten
logical pixels from the bottom-right corner. Invalid or negative extents return
an empty rectangle. `runtime.surface_size()` supplies the latest host-reported
physical extent, including to a newly activated scene after resize. DPI policy
is project-owned; use the same scale for layout and drawing.

Publish visible hit regions to `ui::context::set_widgets` in painter order,
using stable, nonzero `widget_id`s. Intersect each region with its effective
parent/draw clip using `ui::intersect`. Later widgets win overlaps. Panels use
`focusable=false`; disabled widgets still block pointer input. Zero-area widgets
cannot receive focus. Duplicate IDs, invalid rectangles or more than 1024
regions reject the whole update and preserve the previous layout. Storage is
reused, and layout updates preserve surviving focus and capture. Do not reuse
an ID for a different control while a gesture is in progress.

Map host events into semantic `ui::input_event`s in a runtime input interceptor.
The context deliberately does not interpret platform key codes. Send primary
pointer move/press/release, focus-next/previous, activation press/release, and
cancel on focus or pointer-capture loss. Combine simultaneous Enter/Space bindings into a single
activation control. Return `event_result.consumed` to the runtime; apply the
returned `activated` ID once, immediately. Other buttons, wheel input, Escape,
gamepad navigation and shortcuts remain project routing policy. A modal context
consumes the semantic input even outside its regions; the project must also
consume other controls that should be blocked by its modal screen.

Activation occurs on release over the same live, enabled widget. A press
starting outside cannot activate a control on release inside. Captured movement
and release remain consumed outside the bounds. Repeats cannot create extra
activations. Disabling, removing, hiding or losing focus cancels armed controls;
keyboard focus changes cancel a pending keyboard activation. `focus()` permits
explicit initial focus and tab navigation skips panels/disabled controls.

The context owns no callbacks, timers, GPU resources or event queue. Keep it on
the runtime thread and redraw from current state during presentation, which
continues while simulation is paused. Register its interceptor at scene
activation and remove that exact token with `world.on_stop`, as described in
[runtime input](runtime-input.md). Do not use physical input polling for world
actions that must respect UI consumption.

The offline fixture supplies the actual window event bindings: click a scene
object to select it and increment a numeric HUD value, click ground to place a
marker, click Pause, and use Resume or keyboard focus/activation while fixed
simulation is stopped. Its HUD is anchored to the bottom-left corner. The
fixture shares its original embedded font with UI-1; no new library is needed
for layout or interaction. This is a minimal interaction foundation, not an
editable-text, accessibility, flex-layout or general widget-theme toolkit.

## World feedback

`<arc/scene/world_overlay.h>` provides `world_overlay_component`, a transient
scene-owned stream of world-space lines/triangles using the existing renderer
overlay passes. Entity transforms do not apply to this stream. Projects build
their feedback from current world transforms, and clear/update it as targets
move. Inactive or destroyed overlay entities submit nothing. GPU resources
remain backend-owned and use the existing fenced overlay buffers.

The fixture draws a yellow conservative bounds highlight (12 lines) and a cyan
ground ring (64 triangles). It deliberately chooses `always` depth for visible
feedback through geometry; use `tested` for depth-occluded feedback instead.
The ground-plane and selection policy remain project code. No additional mesh,
material, texture or render target is created for these indicators. A secondary
camera texture is deferred until a concrete game needs it.
