#include <arc/scene/components.h>
#include <arc/scene/persistence.h>
#include <arc/scene/runtime_scene.h>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Cooked light units include lux and nit and shadow filtering includes PCSS")
{
    using namespace arc;
    const auto& metadata = ecs::component_metadata<scene::directional_light_component>();
    for (std::uint64_t unit = 0; unit <= 5; ++unit)
    {
        persistence::archive_value intensity_unit;
        intensity_unit.kind = persistence::archive_value_kind::unsigned_integer;
        intensity_unit.unsigned_integer = unit;
        persistence::archive_value filter = intensity_unit;
        filter.unsigned_integer = 3;
        persistence::archive_value shadow;
        shadow.kind = persistence::archive_value_kind::object;
        shadow.object.emplace_back("filter", filter);
        persistence::archive_component_record light;
        light.type = metadata.id;
        light.name = "DirectionalLight";
        light.schema_version = metadata.schema_version;
        light.fields = {{0, "intensityUnit", intensity_unit, false}, {0, "shadow", shadow, false}};
        persistence::archive_document document;
        document.id = {1, 2};
        document.entities.push_back({.id = {3, 4}, .components = {light}});
        const auto cooked = persistence::write_tagged_binary(document, "windows-x64-vulkan12");
        REQUIRE(cooked);
        ecs::world world;
        const auto error = scene::materialize_cooked_scene(world, cooked.value());
        if (unit <= 4)
        {
            INFO(error);
            REQUIRE(error.empty());
            const auto& decoded = world.get<scene::directional_light_component>(world.entities().front());
            CHECK(static_cast<std::uint64_t>(decoded.intensity_unit) == unit);
            CHECK(decoded.shadow.filter == render::shadow_filter::pcss);
        }
        else
        {
            CHECK_FALSE(error.empty());
            CHECK(world.live_count() == 0);
        }
    }
}
