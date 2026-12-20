# Runtime cameras and screen coordinates

The public C++ SDK exposes camera control in `<arc/scene/camera.h>`. Camera
policy belongs to the project. Use `camera_component` for projection, vertical
field of view (radians), orthographic height and clipping planes; use
`transform_component` for pose. Smaller field of view or orthographic height
zooms in. No editor or backend objects are needed.

`select_camera(world, entity)` exclusively enables a camera. It rejects stale,
incomplete or entity-disabled targets without changing the current selection.
`find_active_camera` uses the same selection as render extraction: an eligible
preferred camera, otherwise the first active camera with a transform and an
enabled or absent `active_component`. Handles belong to their ECS world; retain
`framework::runtime_entity` if an entity crosses scene lifetime boundaries.

```cpp
#include <arc/scene/camera.h>
#include <arc/scene/hierarchy.h>

// At a world boundary, after project camera/parent edits:
arc::scene::update_world_transforms(world);
const auto selected = arc::scene::find_active_camera(world);
const auto* camera = world.try_get<arc::scene::camera_component>(selected);
const auto* pose = world.try_get<arc::scene::transform_component>(selected);
arc::scene::camera_view view;
if (camera && pose && arc::scene::make_camera_view(*camera, *pose,
        {.width = 1600, .height = 900, .dpi_scale = 2}, view))
{
    arc::scene::projected_point label;
    if (arc::scene::world_to_screen(view, {0, 1, 0}, label) && label.inside)
    {
        // Draw the label at label.screen in logical surface coordinates.
    }
    arc::scene::camera_ray ray;
    if (arc::scene::screen_to_ray(view, {400, 225}, ray))
    {
        // Center ray: pass ray.origin/direction to raycast_scene, or intersect
        // a project-owned ground plane. UI consumption is handled before this.
    }
}
```

The viewport rectangle is in physical pixels of its containing surface. Input
and output screen coordinates are logical pixels relative to that surface's
top-left corner, with +Y down. Physical coordinates equal logical coordinates
times `dpi_scale`. Viewport offsets support subviews. The caller supplies the
current viewport and DPI; this API does not discover a window or use desktop
coordinates. Projection aspect uses physical width/height.

The snapshot uses the same unjittered matrices as render extraction, including
the cached parented world transform. Rebuild it after pose, hierarchy, viewport
or DPI changes. Call `update_world_transforms` before building a parented view;
a dirty standalone transform uses its local TRS. Avoid updating the complete
hierarchy concurrently with scheduled readers. Scheduled camera edits must
declare the appropriate component access; exclusive selection needs camera
write access and transform/active read access.

Clip depth is 0 at the near plane and 1 at the far plane, nonlinear for
perspective. `screen_to_world` requires a depth in that interval, rather than a
distance in meters. Screen points outside the viewport are permitted. A ray
starts on the near plane and has a normalized world-space direction; orthographic
rays have different origins and parallel directions. The caller chooses query
range and collision policy.

`world_to_screen` can succeed for an offscreen or behind-camera point. Check
`in_front` or `inside` before placing visible UI. `inside` includes all six clip
planes and the front-facing test. A point on a perspective camera's eye plane
cannot be projected. Invalid/nonfinite inputs, zero extents, nonpositive DPI,
invalid projection parameters and singular transforms return false. Output
arguments remain unchanged on failure. Rendering skips an invalid camera view.

Deterministic scene tests cover both projection types, selection/render parity,
zoom, aspect, DPI, viewport offsets, parent transforms, ray queries, clipping and
failure behavior. The external offline fixture compiles only against the installed
SDK, exercises these interfaces in a relocated client, and leaves a selected,
moved orthographic camera for GPU rendering. Its optional GPU run compares the
projected imported object's origin with actual object-ID coverage, across scene
restarts and resize. This is runtime C++ SDK acceptance; the Editor module's
stable C ABI component table is unchanged.
