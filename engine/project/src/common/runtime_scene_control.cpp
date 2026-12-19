#include <arc/project/runtime_scene_control.h>

#include <utility>

namespace arc::project
{
std::uint64_t runtime_scene_control::enqueue(framework::runtime_world_id world, std::optional<assets::asset_guid> scene)
{
    if (!world.valid() || (scene && !scene->valid())) return 0;
    const std::lock_guard lock(mutex_);
    if (pending_ || executing_) return 0;
    pending_ = request{next_request_++, world, scene};
    return pending_->id;
}

std::uint64_t runtime_scene_control::load(framework::runtime_world_id world, assets::asset_guid scene)
{
    return enqueue(world, scene);
}

std::uint64_t runtime_scene_control::restart(framework::runtime_world_id world)
{
    return enqueue(world, std::nullopt);
}

std::optional<scene_transition_result> runtime_scene_control::last_result() const
{
    const std::lock_guard lock(mutex_);
    return result_;
}

std::optional<runtime_scene_control::request> runtime_scene_control::take()
{
    const std::lock_guard lock(mutex_);
    if (!pending_) return {};
    executing_ = true;
    return std::exchange(pending_, std::nullopt);
}

void runtime_scene_control::complete(scene_transition_result result)
{
    const std::lock_guard lock(mutex_);
    result_ = std::move(result);
    executing_ = false;
}
} // namespace arc::project
