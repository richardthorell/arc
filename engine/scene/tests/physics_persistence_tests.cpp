#include <arc/scene/components.h>
#include <arc/scene/persistence.h>
#include <arc/scene/runtime_scene.h>

#include <catch2/catch_test_macros.hpp>

TEST_CASE("Static collision references survive scene encoding and cooked materialization")
{
    using namespace arc;
    persistence::component_persistence_registry registry;
    REQUIRE(scene::register_persistence_components(registry));
    scene::static_collider_component collider;
    collider.shape.guid = *assets::parse_asset_guid("594ed127-954f-59ca-a397-63a606fc4063");
    collider.shape.path_hint = "Content/Collision/floor.arccollision";
    collider.enabled = false;
    const auto type = ecs::component_metadata<scene::static_collider_component>().id;
    persistence::archive_component_record encoded;
    REQUIRE(registry.encode(type, &collider, encoded));
    persistence::archive_document document;
    document.id = {1, 2};
    document.entities.push_back({.id = {3, 4}, .components = {encoded}});
    const auto bytes = persistence::write_tagged_binary(document, "windows-x64-vulkan12");
    REQUIRE(bytes);
    ecs::world world;
    REQUIRE(scene::materialize_cooked_scene(world, bytes.value()).empty());
    const auto entities = world.view<scene::static_collider_component>().entities();
    REQUIRE(world.live_count() == 1);
    REQUIRE(entities.begin() != entities.end());
    const auto& decoded = world.get<scene::static_collider_component>(*entities.begin());
    CHECK(decoded.shape.guid == collider.shape.guid);
    CHECK(decoded.shape.expected_type == assets::asset_types::collision);
    CHECK(decoded.shape.path_hint == collider.shape.path_hint);
    CHECK_FALSE(decoded.enabled);

    SECTION("Malformed and wrong-type references fail without mutating the component")
    {
        for (const auto text : {"invalid", "a7ca55e7-0000-0001-0000-000000000007"})
        {
            auto invalid = encoded;
            invalid.fields.front().value.object[1].value.string = text;
            auto destination = collider;
            destination.enabled = true;
            REQUIRE_FALSE(registry.decode(type, &destination, invalid));
            CHECK(destination.shape.guid == collider.shape.guid);
            CHECK(destination.enabled);
        }
    }
    SECTION("A default unassigned component can be saved")
    {
        const scene::static_collider_component unassigned;
        REQUIRE(registry.encode(type, &unassigned, encoded));
        auto destination = collider;
        REQUIRE(registry.decode(type, &destination, encoded));
        CHECK_FALSE(destination.shape.guid.valid());
        CHECK(destination.enabled);
    }
}
