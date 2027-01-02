#include "BistroData.h"

#include <arc/physics/backend.h>
#include <arc/physics/collision_asset.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
float number(const char* text)
{
    const std::string value{text};
    float result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || !std::isfinite(result))
        throw std::runtime_error("Invalid waypoint coordinate");
    return result;
}

void load(arc::physics::world& world, const char* filename)
{
    std::ifstream source(std::filesystem::u8path(filename), std::ios::binary);
    if (!source) throw std::runtime_error("Cannot open collision source");
    const std::string text{std::istreambuf_iterator<char>{source}, std::istreambuf_iterator<char>{}};
    const auto cooked = arc::physics::cook_collision_asset(text);
    if (!cooked) throw std::runtime_error(cooked.error());
    const auto decoded = arc::physics::decode_collision_asset(cooked.value());
    if (!decoded) throw std::runtime_error(decoded.error());
    const auto shape = arc::physics::create_collision_shape(world, decoded.value());
    if (!shape) throw std::runtime_error(shape.error());
    const auto body = world.create_static_body(shape.value(), {});
    world.destroy_shape(shape.value());
    if (!body) throw std::runtime_error(body.error());
}
} // namespace

// Full-asset, explicitly invoked collision acceptance; normal CI uses the small
// engine fixtures. This checks the authored proxies, not rendering or input.
int main(int argc, char** argv)
{
    try
    {
        if (argc < 7 || (argc - 4) % 3 != 0)
            throw std::runtime_error(
                "Usage: BistroCollisionCheck exterior.arccollision interior.arccollision fps x y z ...");
        const float fps = number(argv[3]);
        if (fps < 1 || fps > 240) throw std::runtime_error("Invalid frame rate");
        auto backend = arc::physics::create_jolt_backend();
        if (!backend) throw std::runtime_error("Cannot initialize Jolt");
        auto created = backend->create_world({});
        if (!created) throw std::runtime_error(created.error());
        auto world = std::move(created.value());
        load(*world, argv[1]);
        load(*world, argv[2]);
        using namespace Bistro::data;
        const auto player =
            world->create_character({height, radius, slopeLimitDegrees, stepHeight, 0.3f, jumpSpeed}, spawn);
        if (!player) throw std::runtime_error(player.error());
        const auto advance = [&]
        {
            const auto stepped = world->advance(1.0 / fps);
            if (!stepped || stepped.value().dropped_seconds > 0)
                throw std::runtime_error("Collision simulation failed or dropped fixed steps");
        };
        for (int frame = 0; frame < static_cast<int>(fps); ++frame)
            advance();
        for (int index = 4; index < argc; index += 3)
        {
            const arc::math::vector3f target{number(argv[index]), number(argv[index + 1]), number(argv[index + 2])};
            bool reached{};
            int frames{};
            for (; frames < static_cast<int>(fps * 30); ++frames)
            {
                const auto state = world->character(player.value());
                if (!state || state->position[1] < recoveryHeight)
                    throw std::runtime_error("Character fell out of the authored collision");
                const float dx = target[0] - state->position[0], dz = target[2] - state->position[2];
                const float distance = std::sqrt(dx * dx + dz * dz);
                if (distance < 0.15f && std::abs(target[1] - state->position[1]) < 0.1f && state->grounded)
                {
                    reached = true;
                    break;
                }
                const float speed = std::min(walkSpeed, distance * fps);
                const arc::math::vector3f velocity =
                    distance > 0.001f ? arc::math::vector3f{dx * speed / distance, 0, dz * speed / distance}
                                      : arc::math::vector3f{};
                if (!world->set_character_input(player.value(), {.horizontal_velocity = velocity}))
                    throw std::runtime_error("Character input was rejected");
                advance();
            }
            const auto state = *world->character(player.value());
            std::cout << std::boolalpha << "{\"waypoint\":" << (index - 4) / 3 << ",\"reached\":" << reached
                      << ",\"frames\":" << frames << ",\"position\":[" << state.position[0] << ',' << state.position[1]
                      << ',' << state.position[2] << "],\"grounded\":" << state.grounded << "}\n";
            if (!reached) throw std::runtime_error("Traversal waypoint blocked or at the wrong floor height");
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
