#include <arc/scene/camera.h>
#include <arc/scene/transforms.h>

#include <cmath>
#include <numbers>

namespace arc::scene
{
namespace
{
bool valid_viewport(const camera_viewport& value) noexcept
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.width) &&
           std::isfinite(value.height) && std::isfinite(value.dpi_scale) && value.width > 0.0f && value.height > 0.0f &&
           value.dpi_scale > 0.0f;
}

bool finite_matrix(const math::matrix4f& value) noexcept
{
    for (std::size_t row = 0; row < 4; ++row)
        for (std::size_t column = 0; column < 4; ++column)
            if (!std::isfinite(value(row, column))) return false;
    return true;
}

bool camera_eligible(const ecs::world& world, ecs::entity entity, bool require_camera_active)
{
    if (!world.alive(entity) || !world.has<transform_component>(entity)) return false;
    const auto* camera = world.try_get<camera_component>(entity);
    const auto* active = world.try_get<active_component>(entity);
    return camera && (!require_camera_active || camera->active) && (!active || active->active);
}

bool divide_point(const math::vector4f& value, math::vector3f& output) noexcept
{
    if (!std::isfinite(value[3]) || std::abs(value[3]) <= 1.0e-8f) return false;
    math::vector3f point{value[0] / value[3], value[1] / value[3], value[2] / value[3]};
    for (std::size_t axis = 0; axis < 3; ++axis)
        if (!std::isfinite(point[axis])) return false;
    output = point;
    return true;
}

math::vector4f homogeneous_point(const math::matrix4f& matrix, const math::vector4f& point) noexcept
{
    math::vector4f result;
    for (std::size_t row = 0; row < 4; ++row)
        result[row] = matrix(row, 0) * point[0] + matrix(row, 1) * point[1] + matrix(row, 2) * point[2] +
                      matrix(row, 3) * point[3];
    return result;
}
} // namespace

ecs::entity find_active_camera(const ecs::world& world, ecs::entity preferred)
{
    if (camera_eligible(world, preferred, true)) return preferred;
    ecs::entity selected{};
    world.view<transform_component, camera_component>().each(
        [&](ecs::entity entity, const transform_component&, const camera_component&)
        {
            if (!selected.valid() && camera_eligible(world, entity, true)) selected = entity;
        });
    return selected;
}

bool select_camera(ecs::world& world, ecs::entity camera)
{
    if (!camera_eligible(world, camera, false)) return false;
    world.view<camera_component>().each([&](ecs::entity entity, const camera_component&)
                                        { world.get<camera_component>(entity).active = entity == camera; });
    return true;
}

bool make_camera_view(const camera_component& camera, const transform_component& transform, camera_viewport viewport,
                      camera_view& output) noexcept
{
    if (!valid_viewport(viewport) || !std::isfinite(camera.near_plane) || !std::isfinite(camera.far_plane) ||
        camera.near_plane <= 0.0f || camera.far_plane <= camera.near_plane)
        return false;
    camera_view result{.viewport = viewport};
    const float aspect = viewport.width / viewport.height;
    if (!std::isfinite(aspect) || aspect <= 0.0f) return false;
    switch (camera.projection)
    {
        case camera_projection::perspective:
            if (!std::isfinite(camera.fov_y_radians) || camera.fov_y_radians <= 0.0f ||
                camera.fov_y_radians >= std::numbers::pi_v<float>)
                return false;
            result.projection = perspective_rh_zo(camera.fov_y_radians, aspect, camera.near_plane, camera.far_plane);
            break;
        case camera_projection::orthographic:
            if (!std::isfinite(camera.orthographic_height) || camera.orthographic_height <= 0.0f) return false;
            result.projection =
                orthographic_rh_zo(camera.orthographic_height, aspect, camera.near_plane, camera.far_plane);
            break;
        default:
            return false;
    }
    const auto world = transform.dirty ? local_matrix(transform) : transform.world;
    if (!finite_matrix(world) || !inverse_affine(world, result.view) || !finite_matrix(result.view) ||
        !finite_matrix(result.projection))
        return false;
    result.view_projection = math::matmul(result.projection, result.view);
    if (!math::try_inverse(result.view_projection, result.inverse_view_projection) ||
        !finite_matrix(result.inverse_view_projection))
        return false;
    output = result;
    return true;
}

bool world_to_screen(const camera_view& camera, const math::vector3f& world, projected_point& output) noexcept
{
    if (!valid_viewport(camera.viewport)) return false;
    const math::vector4f point{world[0], world[1], world[2], 1.0f};
    const auto clip = homogeneous_point(camera.view_projection, point);
    math::vector3f ndc;
    if (!divide_point(clip, ndc)) return false;
    const auto view_point = homogeneous_point(camera.view, point);
    if (!std::isfinite(view_point[2])) return false;
    const auto& viewport = camera.viewport;
    projected_point result;
    result.screen = {(viewport.x + (ndc[0] + 1.0f) * 0.5f * viewport.width) / viewport.dpi_scale,
                     (viewport.y + (1.0f - ndc[1]) * 0.5f * viewport.height) / viewport.dpi_scale};
    if (!std::isfinite(result.screen[0]) || !std::isfinite(result.screen[1])) return false;
    result.depth = ndc[2];
    result.in_front = view_point[2] < 0.0f;
    result.inside = result.in_front && ndc[0] >= -1.0f && ndc[0] <= 1.0f && ndc[1] >= -1.0f && ndc[1] <= 1.0f &&
                    ndc[2] >= 0.0f && ndc[2] <= 1.0f;
    output = result;
    return true;
}

bool screen_to_world(const camera_view& camera, const math::vector2f& screen, float depth,
                     math::vector3f& output) noexcept
{
    if (!valid_viewport(camera.viewport) || !std::isfinite(depth) || depth < 0.0f || depth > 1.0f) return false;
    const auto& viewport = camera.viewport;
    const math::vector4f ndc{2.0f * (screen[0] * viewport.dpi_scale - viewport.x) / viewport.width - 1.0f,
                             1.0f - 2.0f * (screen[1] * viewport.dpi_scale - viewport.y) / viewport.height, depth,
                             1.0f};
    return divide_point(homogeneous_point(camera.inverse_view_projection, ndc), output);
}

bool screen_to_ray(const camera_view& camera, const math::vector2f& screen, camera_ray& output) noexcept
{
    math::vector3f near_point, far_point;
    if (!screen_to_world(camera, screen, 0.0f, near_point) || !screen_to_world(camera, screen, 1.0f, far_point))
        return false;
    const math::vector3f delta = far_point - near_point;
    const float length = math::length(delta);
    if (!std::isfinite(length) || length <= 1.0e-8f) return false;
    output = {.origin = near_point, .direction = delta / length};
    return true;
}
} // namespace arc::scene
