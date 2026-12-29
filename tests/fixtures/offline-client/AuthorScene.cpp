#include "OfflineFixtureRuntime.reflection.h"
#include "DataAcceptance.h"
#include "AudioFixtureAsset.h"
#include "ParticleAcceptance.h"
#include <arc/scene/persistence.h>
#include <arc/scene/runtime_scene.h>

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

// Shipping acceptance has no editor host. Author through the public SDK so
// serialization and integrity metadata follow the same document contract.
int main(int argc, char** argv)
{
    if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--visual-only")) return 2;
    try
    {
        arc::scene::runtime_scene_registry project;
        if (!OfflineFixture::generated::register_scene_components(project))
            throw std::runtime_error("Cannot register fixture components");
        auto components = project.components();
        arc::persistence::schema_migration_registry migrations;
        if (!arc::scene::register_persistence_components(components) ||
            !arc::scene::register_persistence_migrations(migrations))
            throw std::runtime_error("Cannot register scene persistence");

        std::ifstream input(argv[1], std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open fixture scene");
        const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        input.close();
        auto source = arc::persistence::read_reflected_json(text, components, &migrations);
        if (!source.succeeded() || !source.integrity_verified || source.document.entities.empty())
            throw std::runtime_error("Cannot read fixture scene: " + source.error);

        std::ifstream visual_input(argv[2], std::ios::binary);
        if (!visual_input) throw std::runtime_error("Cannot open visual fixture input");
        const std::string visual_text{std::istreambuf_iterator<char>(visual_input), std::istreambuf_iterator<char>()};
        auto visual = arc::persistence::read_reflected_json(visual_text, components, &migrations);
        if (!visual.succeeded()) throw std::runtime_error("Cannot read visual fixture: " + visual.error);
        for (auto& entity : visual.document.entities)
            source.document.entities.push_back(std::move(entity));
        for (auto& dependency : visual.document.dependencies)
            source.document.dependencies.push_back(std::move(dependency));
        offline_fixture::author_particle_prototype(source.document, components);
        offline_fixture::author_audio_fixture(std::filesystem::path(argv[1]).parent_path().parent_path());
        source.document.dependencies.push_back({.reference = {.guid = offline_fixture::audio_clip_guid,
                                                              .expected_type = arc::assets::asset_types::audio_clip,
                                                              .path_hint = "Content/Audio/Trigger.wav"}});
        if (argc == 3)
        {
            const OfflineFixture::gameplay_stats_component definition{.health = 37.0F};
            const auto data = arc::persistence::make_data_asset(
                offline_fixture::data_definition_guid, "Fixture definition",
                arc::ecs::component_metadata<OfflineFixture::gameplay_stats_component>().id, &definition, components);
            if (!data) throw std::runtime_error(data.error().message);
            const auto json = arc::persistence::write_reflected_json(data.value(), true);
            if (!json) throw std::runtime_error(json.error().message);
            const auto path =
                std::filesystem::path(argv[1]).parent_path().parent_path() / "Data" / "Definition.arcdata";
            std::filesystem::create_directories(path.parent_path());
            const auto saved_data = arc::persistence::document_store{0}.save_json(path, json.value());
            if (!saved_data.succeeded) throw std::runtime_error(saved_data.error);
            const OfflineFixture::gameplay_stats_component value{.health = 73.0F};
            arc::persistence::archive_component_record record;
            const auto encoded = components.encode(
                arc::ecs::component_metadata<OfflineFixture::gameplay_stats_component>().id, &value, record);
            if (!encoded) throw std::runtime_error(encoded.error().message);
            source.document.entities.front().components.push_back(std::move(record));
        }
        source.document.dependencies.push_back({.reference = {.guid = offline_fixture::data_definition_guid,
                                                              .expected_type = arc::assets::asset_types::data_asset,
                                                              .path_hint = "Content/Data/Definition.arcdata"}});
        const auto output = arc::persistence::write_reflected_json(source.document, true);
        if (!output) throw std::runtime_error(output.error().message);
        const auto saved = arc::persistence::document_store{0}.save_json(argv[1], output.value());
        if (!saved.succeeded) throw std::runtime_error(saved.error);
        std::cout << (argc == 3 ? "ARC offline authored value 73\n" : "ARC offline visual scene authored\n");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
