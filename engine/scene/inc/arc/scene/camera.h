#pragma once

#include <arc/ecs/world.h>
#include <arc/scene/components.h>

namespace arc::scene
{

/** Physical-pixel viewport in its containing surface. Screen coordinates are
 * logical pixels, top-left origin, +Y down; physical pixels = logical * dpi_scale. */
struct camera_viewport
{
    float x{};
    float y{};
    float width{};
    float height{};
    float dpi_scale{1.0f};
};

/** Unjittered camera snapshot. Rebuild after camera, hierarchy, viewport or DPI changes.
 * Matrices use right-handed -Z forward and 0..1 clip depth, independent of backend. */
struct camera_view
{
    camera_viewport viewport{};
    math::matrix4f view{};
    math::matrix4f projection{};
    math::matrix4f view_projection{};
    math::matrix4f inverse_view_projection{};
};

struct projected_point
{
    math::vector2f screen{};
    float depth{}; ///< Nonlinear clip depth: near = 0, far = 1.
    bool in_front{};
    bool inside{}; ///< In front and inside all six unjittered clip planes.
};

struct camera_ray
{
    math::vector3f origin{};    ///< Near-plane point, for both projection types.
    math::vector3f direction{}; ///< Unit world-space direction towards the far plane.
};

/** Same selection used by render_scene: eligible preferred camera, otherwise first
 * active camera with a transform and an enabled (or absent) active_component.
 * Entity handles are local to this world. No hierarchy caches are changed. */
[[nodiscard]] ecs::entity find_active_camera(const ecs::world& world, ecs::entity preferred = {});

/** Exclusively enable this camera, leaving all others disabled. Invalid, incomplete
 * or entity-disabled targets fail without changes. Call outside scheduled work, or
 * declare camera write and transform/active read access in the owning ECS system. */
[[nodiscard]] bool select_camera(ecs::world& world, ecs::entity camera);

/** Build from a current world transform (call update_world_transforms after hierarchy
 * edits). A dirty standalone transform uses its local TRS. Invalid projection,
 * viewport or singular/nonfinite transforms fail without changing output. Zoom is
 * controlled by camera_component::fov_y_radians or orthographic_height. */
[[nodiscard]] bool make_camera_view(const camera_component& camera, const transform_component& transform,
                                    camera_viewport viewport, camera_view& output) noexcept;

/** Offscreen/behind-camera points succeed but set inside=false; points on the
 * perspective camera plane and nonfinite inputs fail. All outputs are unchanged on failure. */
[[nodiscard]] bool world_to_screen(const camera_view& camera, const math::vector3f& world,
                                   projected_point& output) noexcept;
/** Depth must be in [0,1]. Screen coordinates outside the viewport are permitted. */
[[nodiscard]] bool screen_to_world(const camera_view& camera, const math::vector2f& screen, float depth,
                                   math::vector3f& output) noexcept;
[[nodiscard]] bool screen_to_ray(const camera_view& camera, const math::vector2f& screen, camera_ray& output) noexcept;

} // namespace arc::scene
