#pragma once

#include <arc/vfx/vfx.h>

#include <cstddef>
#include <span>
#include <vector>

namespace arc::vfx
{

/** Bounded mesh-particle fallback. No GPU simulation features are required. */
struct cpu_burst_definition
{
    emitter_definition emitter{};
    math::vector3f velocity_spread{};
    math::vector3f acceleration{};
    float size{0.1F};
    std::uint32_t seed{1};
};

struct cpu_particle
{
    math::vector3f position{};
    math::vector3f velocity{};
    float age{};
    float lifetime{};
};

/**
 * Explicit event-driven bursts, with storage reserved at configuration time.
 * Burst admission is capped by both spawn_batch_size and remaining capacity.
 * No automatic spawn-rate/looping policy is applied by this event emitter.
 * Local particles follow set_origin; world particles retain their birth origin.
 */
class cpu_particle_emitter
{
public:
    [[nodiscard]] bool configure(const cpu_burst_definition& definition);
    [[nodiscard]] bool set_origin(math::vector3f origin) noexcept;
    [[nodiscard]] std::uint32_t burst(std::uint32_t requested) noexcept;
    /** Invalid or negative time leaves state unchanged. Zero time is a no-op. */
    [[nodiscard]] bool step(float delta_seconds) noexcept;
    /** Clears live particles and restores the seed, retaining reserved storage. */
    void reset() noexcept;

    [[nodiscard]] std::span<const cpu_particle> particles() const noexcept;
    [[nodiscard]] math::vector3f world_position(const cpu_particle& particle) const noexcept;
    [[nodiscard]] const cpu_burst_definition& definition() const noexcept;
    [[nodiscard]] std::size_t storage_capacity() const noexcept;
    [[nodiscard]] bool configured() const noexcept;

private:
    [[nodiscard]] float random_unit() noexcept;
    cpu_burst_definition definition_{};
    std::vector<cpu_particle> particles_;
    math::vector3f origin_{};
    std::uint32_t random_state_{};
    bool configured_{};
};

} // namespace arc::vfx
