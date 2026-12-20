#include "OfflineFixtureRuntime.reflection.h"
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
        {
            // The generated GLB box spans [-1,1]. Persist its query bounds so
            // CPU interaction does not depend on later graphics resource creation.
            const arc::scene::bounds_component bounds{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}};
            arc::persistence::archive_component_record record;
            const auto encoded =
                components.encode(arc::ecs::component_metadata<arc::scene::bounds_component>().id, &bounds, record);
            if (!encoded) throw std::runtime_error(encoded.error().message);
            entity.components.push_back(std::move(record));
            source.document.entities.push_back(std::move(entity));
        }
        for (auto& dependency : visual.document.dependencies)
            source.document.dependencies.push_back(std::move(dependency));
        if (argc == 3)
        {
            const OfflineFixture::gameplay_stats_component value{.health = 73.0F};
            arc::persistence::archive_component_record record;
            const auto encoded = components.encode(
                arc::ecs::component_metadata<OfflineFixture::gameplay_stats_component>().id, &value, record);
            if (!encoded) throw std::runtime_error(encoded.error().message);
            source.document.entities.front().components.push_back(std::move(record));
        }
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
