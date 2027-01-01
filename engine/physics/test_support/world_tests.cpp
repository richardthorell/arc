#include <arc/physics/backend.h>
#include <arc/physics/collision_asset.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
using namespace arc::physics;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
world_ptr make_world(backend& backend)
{
    auto created = backend.create_world({});
    require(created.has_value(), "world creation");
    return std::move(created).value();
}
body_handle box(world& world, arc::math::vector3f half, arc::math::vector3f position,
                arc::math::quaternion<float> rotation = {})
{
    auto shape = world.create_shape(box_shape{half});
    require(shape.has_value(), "box shape");
    auto body = world.create_static_body(shape.value(), {position, rotation});
    require(body.has_value(), "static body");
    require(world.destroy_shape(shape.value()), "body retains shape after handle release");
    return body.value();
}
character_handle player(world& world, arc::math::vector3f position = {0.0f, 0.1f, 0.0f})
{
    auto created = world.create_character({}, position);
    require(created.has_value(), "character creation");
    return created.value();
}
void simulate(world& world, unsigned frames, double delta = 1.0 / 60.0)
{
    for (unsigned i = 0; i < frames; ++i)
        require(world.advance(delta).has_value(), "fixed update");
}
void ground(world& world)
{
    box(world, {20.0f, 0.5f, 20.0f}, {0.0f, -0.5f, 0.0f});
}
void clock_and_lifetime()
{
    auto backend = create_jolt_backend();
    require(backend && backend->initialized(), "Jolt initializes");
    float previous{};
    for (unsigned fps : {30u, 60u, 120u})
    {
        auto world = make_world(*backend);
        ground(*world);
        auto character = player(*world);
        simulate(*world, 60);
        require(world->character(character)->grounded, "floor grounding");
        require(world->set_character_input(character, {{3.0f, 0.0f, 0.0f}, false}), "movement input");
        simulate(*world, fps * 2, 1.0 / fps);
        const auto state = world->character(character).value();
        require(std::abs(state.position[0] - 6.0f) < 0.03f, "elapsed-time movement");
        if (fps != 30) require(std::abs(state.position[0] - previous) < 1.0e-5f, "30/60/120 Hz equivalence");
        previous = state.position[0];
        require(!world->advance(-1.0), "reject negative elapsed time");
        require(!world->advance(std::numeric_limits<double>::infinity()), "reject infinite elapsed time");
        const auto stalled = world->advance(1.0);
        require(stalled && stalled.value().steps == 8 && stalled.value().dropped_seconds > 0.8,
                "bounded catch-up reports discarded time");
    }
    auto surviving_world = make_world(*backend);
    ground(*surviving_world);
    const auto character = player(*surviving_world);
    backend.reset();
    simulate(*surviving_world, 60);
    require(surviving_world->character(character)->grounded, "world retains solver lifetime");
    auto replacement = create_jolt_backend();
    require(replacement != nullptr, "concurrent backend owners");
    auto other_world = make_world(*replacement);
    require(!other_world->character(character), "foreign character handle rejected");
    require(surviving_world->destroy_character(character), "character destruction");
    require(!surviving_world->character(character), "stale character handle rejected");
}
void walls_pause_jump_reset()
{
    auto backend = create_jolt_backend();
    auto world = make_world(*backend);
    ground(*world);
    box(*world, {0.1f, 2.0f, 5.0f}, {2.0f, 2.0f, 0.0f});
    box(*world, {5.0f, 2.0f, 0.1f}, {0.0f, 2.0f, 2.0f});
    const auto character = player(*world);
    simulate(*world, 60);
    require(world->set_character_input(character, {{3.0f, 0.0f, 1.0f}, false}), "diagonal input");
    simulate(*world, 180);
    auto state = world->character(character).value();
    require(state.position[0] > 1.5f && state.position[0] < 1.65f, "wall blocks capsule");
    require(state.position[2] > 1.5f && state.position[2] < 1.65f, "wall sliding reaches corner");
    require(!world->teleport_character(character, {2.0f, 0.1f, 0.0f}), "reject teleport inside wall");
    require(world->character(character)->position[0] == state.position[0], "failed teleport retains pose");
    world->set_paused(true);
    simulate(*world, 30, 0.1);
    require(world->character(character)->position[0] == state.position[0], "pause freezes simulation");
    world->set_paused(false);
    require(world->teleport_character(character, {0.0f, 0.1f, 0.0f}), "reset to known spawn");
    simulate(*world, 60);
    state = world->character(character).value();
    require(std::abs(state.position[0]) < 0.001f, "reset clears stale movement");
    require(world->set_character_input(character, {{}, true}), "jump input");
    simulate(*world, 15);
    require(world->character(character)->position[1] > 0.5f, "grounded jump rises");
    world->clear_inputs();
    simulate(*world, 120);
    require(world->character(character)->grounded, "jump lands");
    require(world->character(character)->position[1] < 0.1f, "no repeated queued jump");
}
void steps_slopes_meshes()
{
    auto backend = create_jolt_backend();
    {
        auto world = make_world(*backend);
        ground(*world);
        box(*world, {0.5f, 0.1f, 2.0f}, {1.0f, 0.1f, 0.0f});
        box(*world, {0.5f, 0.2f, 2.0f}, {2.0f, 0.2f, 0.0f});
        const auto character = player(*world);
        simulate(*world, 30);
        world->set_character_input(character, {{1.0f, 0.0f, 0.0f}, false});
        simulate(*world, 130);
        const auto state = world->character(character).value();
        require(state.position[0] > 1.9f && state.position[1] > 0.35f, "climb two 20 cm steps");
    }
    for (const float degrees : {30.0f, 60.0f})
    {
        auto world = make_world(*backend);
        ground(*world);
        const float angle = degrees * 0.01745329252f;
        box(*world, {3.0f, 0.1f, 2.0f}, {3.0f, 3.0f * std::sin(angle), 0.0f},
            {0.0f, 0.0f, std::sin(angle * 0.5f), std::cos(angle * 0.5f)});
        const auto character = player(*world);
        simulate(*world, 30);
        world->set_character_input(character, {{2.0f, 0.0f, 0.0f}, false});
        simulate(*world, 180);
        const auto state = world->character(character).value();
        if (degrees < 45.0f)
            require(state.position[0] > 3.0f && state.position[1] > 1.0f, "walkable slope");
        else
            require(state.position[1] < 0.5f, "steep slope rejected");
    }
    auto world = make_world(*backend);
    const arc::math::vector3f vertices[]{{-5, 0, -5}, {-5, 0, 5}, {5, 0, 5}, {5, 0, -5}};
    const std::uint32_t indices[]{0, 1, 2, 0, 2, 3};
    const auto shape = world->create_mesh_shape(vertices, indices);
    require(shape.has_value(), "simplified collision mesh");
    require(world->create_static_body(shape.value(), {}).has_value(), "mesh body");
    const auto character = player(*world);
    simulate(*world, 120);
    require(world->character(character)->grounded, "mesh floor grounds character");
    const std::uint32_t invalid[]{0, 1, 7};
    require(!world->create_mesh_shape(vertices, invalid), "invalid mesh indices rejected");
}

void cooked_collision()
{
    auto backend = create_jolt_backend();
    auto world = make_world(*backend);
    for (const auto* source :
         {R"({"version":1,"kind":"box","halfExtents":[2,0.5,2]})", R"({"version":1,"kind":"sphere","radius":1})",
          R"({"version":1,"kind":"capsule","radius":0.3,"halfHeight":0.6})",
          R"({"version":1,"kind":"mesh","vertices":[[-2,0,-2],[-2,0,2],[2,0,2]],"indices":[0,1,2]})"})
    {
        const auto bytes = cook_collision_asset(source);
        require(bytes.has_value(), "collision cooking");
        const auto repeated = cook_collision_asset(source);
        require(repeated && repeated.value() == bytes.value(), "deterministic collision bytes");
        const auto asset = decode_collision_asset(bytes.value());
        require(asset.has_value(), "cooked collision decode");
        require(create_collision_shape(*world, asset.value()).has_value(), "cooked geometry creates solver shape");
        auto corrupt = bytes.value();
        corrupt.front() = std::byte{0};
        require(!decode_collision_asset(corrupt), "invalid collision header rejected");
        corrupt = bytes.value();
        corrupt.pop_back();
        require(!decode_collision_asset(corrupt), "truncated collision payload rejected");
        corrupt = bytes.value();
        corrupt.push_back(std::byte{0});
        require(!decode_collision_asset(corrupt), "trailing collision bytes rejected");
    }
    require(!cook_collision_asset(R"({"version":2,"kind":"sphere","radius":1})"), "unknown collision version");
    require(!cook_collision_asset(R"({"version":1,"kind":"box","halfExtents":[1,0,1]})"), "zero collision extent");
    require(!cook_collision_asset(R"({"version":1,"kind":"mesh","vertices":[[0,0,0]],"indices":[0,1,2]})"),
            "bad collision indices");
}
} // namespace

int main()
{
    try
    {
        clock_and_lifetime();
        walls_pause_jump_reset();
        steps_slopes_meshes();
        cooked_collision();
        std::cout << "Physics world, lifetime, clock and collision fixtures passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Physics fixture failed: " << error.what() << '\n';
        return 1;
    }
}
