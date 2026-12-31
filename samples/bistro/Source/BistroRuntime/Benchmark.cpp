#include "BistroBenchmarkData.h"
#include <arc/ecs/system.h>
#include <arc/project/runtime_benchmark_service.h>
#include <arc/scene/components.h>
#include <arc/scene/hierarchy.h>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace Bistro
{
bool present_benchmark(arc::ecs::system_context& context)
{
    using namespace arc;
    auto* benchmark = context.service<project::runtime_benchmark_service>(project::runtime_benchmark_service_id);
    if (!benchmark || benchmark->completed) return false;
    math::vector3f position, target;
    if (benchmark->options.bookmark == "route")
    {
        const auto& route = data::benchmark_route;
        const auto seconds = std::fmod(benchmark->elapsed_seconds, std::end(route)[-1].seconds);
        const auto next = std::upper_bound(std::begin(route), std::end(route), seconds,
                                           [](double t, const auto& key) { return t < key.seconds; });
        const auto& before = next[-1];
        const float t = static_cast<float>((seconds - before.seconds) / (next->seconds - before.seconds));
        position = before.position * (1 - t) + next->position * t;
        target = before.target * (1 - t) + next->target * t;
    }
    else
    {
        const auto view = std::find_if(std::begin(data::benchmark_views), std::end(data::benchmark_views),
                                       [&](const auto& item) { return item.id == benchmark->options.bookmark; });
        if (view == std::end(data::benchmark_views)) throw std::runtime_error("Unknown Bistro benchmark bookmark");
        position = view->position;
        target = view->target;
    }
    const auto direction = target - position;
    const auto horizontal = std::hypot(direction[0], direction[2]);
    if (horizontal < 1e-5f && std::abs(direction[1]) < 1e-5f)
        throw std::runtime_error("Interpolated benchmark camera has a zero viewing direction");
    const auto yaw = std::atan2(-direction[0], -direction[2]);
    const auto pitch = std::atan2(direction[1], horizontal);
    auto& entities = context.owner();
    for (const auto entity : entities.view<scene::camera_component, scene::name_component>().entities())
    {
        if (std::as_const(entities).get<scene::name_component>(entity).value != "Bistro Camera") continue;
        auto& transform = entities.get<scene::transform_component>(entity);
        transform.set_position(position);
        transform.set_rotation(math::from_axis_angle(math::vector3f{0, 1, 0}, yaw) *
                               math::from_axis_angle(math::vector3f{1, 0, 0}, pitch));
        scene::mark_transform_subtree_dirty(entities, entity);
        benchmark->view_selected = true;
        return true;
    }
    throw std::runtime_error("Bistro benchmark camera is missing");
}
} // namespace Bistro
