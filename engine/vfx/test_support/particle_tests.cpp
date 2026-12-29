#include <arc/vfx/cpu_particles.h>

#include <cmath>
#include <iostream>
#include <limits>

namespace
{
bool near(arc::math::vector3f a, arc::math::vector3f b)
{
    return std::abs(a[0] - b[0]) < 0.0001F && std::abs(a[1] - b[1]) < 0.0001F && std::abs(a[2] - b[2]) < 0.0001F;
}
bool check(bool value, const char* message)
{
    if (!value) std::cerr << message << '\n';
    return value;
}
} // namespace

int main()
{
    using namespace arc;
    vfx::cpu_particle_emitter emitter;
    vfx::cpu_burst_definition definition;
    definition.emitter.capacity = {8, 3};
    definition.emitter.lifetime_min = definition.emitter.lifetime_max = 2;
    definition.emitter.initial_velocity = {2, 4, 0};
    definition.acceleration = {0, -2, 0};
    definition.emitter.space = vfx::simulation_space::world;
    if (!check(emitter.burst(1) == 0 && emitter.configure(definition), "unconfigured burst/configure")) return 1;
    const auto capacity = emitter.storage_capacity();
    if (!check(emitter.set_origin({1, 2, 3}) && emitter.burst(100) == 3 && emitter.burst(3) == 3 &&
                   emitter.burst(3) == 2 && emitter.burst(1) == 0,
               "burst admission bounds"))
        return 2;
    if (!check(emitter.step(0.5F) && near(emitter.particles()[0].position, {2, 3.75F, 3}),
               "constant-acceleration integration"))
        return 3;
    const auto position = emitter.particles()[0].position;
    auto invalid = definition;
    invalid.size = 0;
    if (!check(!emitter.configure(invalid) && !emitter.step(-1) &&
                   !emitter.step(std::numeric_limits<float>::infinity()) &&
                   !emitter.set_origin({std::numeric_limits<float>::quiet_NaN(), 0, 0}) &&
                   near(position, emitter.particles()[0].position) && emitter.particles().size() == 8,
               "invalid requests preserve last good state"))
        return 4;
    if (!check(emitter.step(1.5F) && emitter.particles().empty(), "exact lifetime expiration")) return 5;
    for (unsigned cycle = 0; cycle != 256; ++cycle)
    {
        if (!check(emitter.burst(3) == 3 && emitter.step(2) && emitter.particles().empty() &&
                       emitter.storage_capacity() == capacity,
                   "repeat burst storage/lifetime"))
            return 6;
    }
    definition.velocity_spread = {1, 2, 3};
    definition.emitter.lifetime_min = 1;
    if (!check(emitter.configure(definition) && emitter.burst(1) == 1, "random burst")) return 7;
    const auto first = emitter.particles()[0];
    emitter.reset();
    if (!check(emitter.burst(1) == 1 && near(first.velocity, emitter.particles()[0].velocity) &&
                   first.lifetime == emitter.particles()[0].lifetime,
               "deterministic seed reset"))
        return 8;
    if (!check(emitter.set_origin({9, 8, 7}) && near(emitter.world_position(emitter.particles()[0]), {}),
               "world particles keep their birth position"))
        return 9;
    definition.emitter.space = vfx::simulation_space::local;
    if (!check(emitter.configure(definition) && emitter.burst(1) == 1 && emitter.set_origin({9, 8, 7}) &&
                   near(emitter.world_position(emitter.particles()[0]), {9, 8, 7}),
               "local particles follow origin"))
        return 10;
    definition.velocity_spread[0] = -1;
    if (!check(!emitter.configure(definition), "negative velocity spread rejected")) return 11;
    definition.velocity_spread = {};
    definition.acceleration[0] = std::numeric_limits<float>::infinity();
    if (!check(!emitter.configure(definition), "non-finite acceleration rejected")) return 12;
    std::cout << "CPU particle capacity, integration, lifetime, seed and 256 repeat cycles passed\n";
}
