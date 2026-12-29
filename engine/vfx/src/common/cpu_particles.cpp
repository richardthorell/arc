#include <arc/vfx/cpu_particles.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace arc::vfx
{
namespace
{
bool finite(math::vector3f value) noexcept
{
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}
} // namespace

bool cpu_particle_emitter::configure(const cpu_burst_definition& definition)
{
    if (validate(definition.emitter) != validation_error::none || !finite(definition.velocity_spread) ||
        !finite(definition.acceleration) || !std::isfinite(definition.size) || definition.size <= 0 ||
        (definition.emitter.space != simulation_space::local && definition.emitter.space != simulation_space::world))
        return false;
    for (unsigned axis = 0; axis != 3; ++axis)
    {
        if (definition.velocity_spread[axis] < 0 ||
            !std::isfinite(std::abs(definition.emitter.initial_velocity[axis]) + definition.velocity_spread[axis]))
            return false;
    }
    // Allocate before changing the active configuration, so allocation failure
    // cannot leave a partially reconfigured emitter.
    std::vector<cpu_particle> storage;
    storage.reserve(definition.emitter.capacity.max_particles);
    particles_ = std::move(storage);
    definition_ = definition;
    origin_ = {};
    configured_ = true;
    reset();
    return true;
}

bool cpu_particle_emitter::set_origin(math::vector3f origin) noexcept
{
    if (!finite(origin)) return false;
    origin_ = origin;
    return true;
}

float cpu_particle_emitter::random_unit() noexcept
{
    random_state_ = random_state_ * 1664525u + 1013904223u;
    return static_cast<float>(random_state_ >> 8) * (1.0F / 16777216.0F);
}

std::uint32_t cpu_particle_emitter::burst(std::uint32_t requested) noexcept
{
    if (!configured_) return 0;
    const auto& emitter = definition_.emitter;
    const auto available = emitter.capacity.max_particles - static_cast<std::uint32_t>(particles_.size());
    const auto count = std::min({requested, available, emitter.capacity.spawn_batch_size});
    for (std::uint32_t index = 0; index != count; ++index)
    {
        cpu_particle particle;
        particle.position = emitter.space == simulation_space::world ? origin_ : math::vector3f{};
        particle.lifetime = std::lerp(emitter.lifetime_min, emitter.lifetime_max, random_unit());
        for (unsigned axis = 0; axis != 3; ++axis)
            particle.velocity[axis] =
                emitter.initial_velocity[axis] + (2.0F * random_unit() - 1.0F) * definition_.velocity_spread[axis];
        particles_.push_back(particle);
    }
    return count;
}

bool cpu_particle_emitter::step(float delta_seconds) noexcept
{
    if (!std::isfinite(delta_seconds) || delta_seconds < 0) return false;
    if (!configured_ || delta_seconds == 0) return true;
    std::size_t kept{};
    for (auto particle : particles_)
    {
        const auto age = static_cast<double>(particle.age) + delta_seconds;
        if (age >= particle.lifetime) continue;
        particle.age = static_cast<float>(age);
        for (unsigned axis = 0; axis != 3; ++axis)
        {
            const double acceleration = definition_.acceleration[axis];
            const double time = delta_seconds;
            particle.position[axis] =
                static_cast<float>(particle.position[axis] + static_cast<double>(particle.velocity[axis]) * time +
                                   0.5 * acceleration * time * time);
            particle.velocity[axis] = static_cast<float>(particle.velocity[axis] + acceleration * time);
        }
        // Extreme but finite caller values may exceed float geometry range.
        // Retire that particle instead of passing non-finite data to rendering.
        if (!finite(particle.position) || !finite(particle.velocity) || !finite(world_position(particle))) continue;
        particles_[kept++] = particle;
    }
    particles_.resize(kept);
    return true;
}

void cpu_particle_emitter::reset() noexcept
{
    particles_.clear();
    random_state_ = definition_.seed;
}

std::span<const cpu_particle> cpu_particle_emitter::particles() const noexcept
{
    return particles_;
}

math::vector3f cpu_particle_emitter::world_position(const cpu_particle& particle) const noexcept
{
    return definition_.emitter.space == simulation_space::local ? particle.position + origin_ : particle.position;
}

const cpu_burst_definition& cpu_particle_emitter::definition() const noexcept
{
    return definition_;
}

std::size_t cpu_particle_emitter::storage_capacity() const noexcept
{
    return particles_.capacity();
}

bool cpu_particle_emitter::configured() const noexcept
{
    return configured_;
}

} // namespace arc::vfx
