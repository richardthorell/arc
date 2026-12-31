#include <arc/editor/arc_host.h>
#include <arc/editor/scene_document.h>
#include <arc/project/project.h>
#include <arc/editor/data_asset_document.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

// A CPU acceptance driver for the same commands used by the Inspector and Play
// toolbar. The external project's module uses only installed public SDK headers.
int main(int argc, char** argv)
{
    if (argc == 4 && std::string_view(argv[1]) == "--validate-scene")
    {
        // Read-only file validation uses the same loader as project open. It is
        // useful before starting an interactive editor for a large imported scene.
        arc::render::renderer renderer;
        arc::editor::editor_scene_state scene;
        scene.project_root = std::filesystem::absolute(argv[2]);
        for (const auto& entry : std::filesystem::directory_iterator(scene.project_root))
        {
            if (entry.path().extension() != ".arcproject") continue;
            const auto descriptor = arc::project::load_descriptor(entry.path());
            if (!descriptor) return 1;
            const auto context = arc::project::resolve_context(entry.path(), descriptor.value());
            if (!context) return 1;
            scene.project_asset_roots = context.value().asset_roots;
        }
        const auto result = arc::editor::load_scene_document(scene, renderer, argv[2], argv[3]);
        std::cout << result.message << '\n';
        for (const auto& diagnostic : result.diagnostics)
            std::cout << diagnostic << '\n';
        std::cout << "Entities: " << result.entity_count << '\n';
        return result.succeeded && result.diagnostics.empty() ? 0 : 1;
    }
    const bool capture_baseline = argc == 7 && std::string_view(argv[4]) == "--capture-baseline";
    if (argc != 5 && !capture_baseline) return 2;
    try
    {
        std::cout << std::unitbuf;
        const std::filesystem::path root{argv[1]};
        arc::editor::arc_host_manager manager;
        auto host = manager.acquire(std::make_unique<arc::render::renderer>());
        arc::editor::editor_asset_state assets;
        assets.root = root / "Content";
        const auto require = [](const auto& result)
        {
            if (!result.succeeded)
            {
                std::cerr << "Offline command rejected: " << result.error << '\n';
                throw std::runtime_error("Offline Inspector/Play command failed: " + result.error);
            }
        };
        std::cerr << "Offline acceptance: opening project\n";
        require(host->open_project({.name = "OfflineFixture",
                                    .root = root,
                                    .project_guid = argv[2],
                                    .engine_version = argv[3],
                                    .editor_module_id = capture_baseline ? "" : "OfflineFixture.editor",
                                    .editor_module_path = capture_baseline ? "" : argv[4]},
                                   assets));
        const auto scene = root / "Content" / "Scenes" / "Startup.arcscene";
        std::cerr << "Offline acceptance: opening scene\n";
        require(host->execute(arc::editor::host_open_scene_command{.path = scene}));
        std::cerr << "Offline acceptance: scene opened\n";
        if (capture_baseline)
        {
            const auto snapshot = host->scene_snapshot();
            const auto entity = std::find_if(snapshot.entities.begin(), snapshot.entities.end(),
                                             [](const auto& candidate) { return candidate.name == "Floor"; });
            if (entity == snapshot.entities.end()) throw std::runtime_error("Baseline fixture has no Floor");
            require(host->execute(arc::editor::host_select_entity_command{.entity = entity->entity}));
            auto transform = host->selected_entity_snapshot().transform.value();
            transform.position.x += std::stof(argv[6]);
            require(host->execute(
                arc::editor::host_set_transform_command{.entity = entity->entity, .transform = transform}));
            const auto capture = host->execute(arc::editor::host_autosave_scene_command{.path = argv[5]});
            require(capture);
            std::ofstream report(std::string(argv[5]) + ".response.json");
            report << arc::editor::to_json(capture);
            if (!report) throw std::runtime_error("Cannot write baseline capture response");
            return 0;
        }
        require(host->execute(
            arc::editor::host_create_entity_command{.kind = arc::editor::host_create_entity_kind::empty}));
        const auto guid = host->selected_entity_snapshot().guid;
        require(host->execute(arc::editor::host_component_operation_command{
            .operation = arc::editor::host_component_operation::add, .component = "91d8467f81dc4f26a40f065463e82941"}));

        require(host->execute(arc::editor::host_patch_project_component_command{
            .component = "gameplay_stats_component", .field = "health", .value_json = "37"}));
        const auto data_path = root / "Content" / "Data" / "Definition.arcdata";
        std::filesystem::create_directories(data_path.parent_path());
        const auto definition = arc::editor::save_project_component_data_asset(
            host->scene_state(), *arc::ecs::parse_entity_guid(guid),
            *arc::ecs::parse_component_type_id("91d8467f81dc4f26a40f065463e82941"), {0xda7a0ff100000001ull, 1},
            data_path);
        if (!definition.succeeded) throw std::runtime_error(definition.error);
        std::cout << "ARC offline Inspector data definition value 37\n";
        require(host->execute(arc::editor::host_patch_project_component_command{
            .component = "gameplay_stats_component", .field = "health", .value_json = "73"}));
        std::cerr << "Offline acceptance: saving scene\n";
        require(host->execute(arc::editor::host_save_scene_command{}));
        std::cerr << "Offline acceptance: reopening scene\n";
        require(host->execute(arc::editor::host_open_scene_command{.path = scene}));
        std::cerr << "Offline acceptance: scene reopened\n";
        const auto snapshot = host->scene_snapshot();
        const auto entity = std::find_if(snapshot.entities.begin(), snapshot.entities.end(),
                                         [&](const auto& candidate) { return candidate.guid == guid; });
        if (entity == snapshot.entities.end()) throw std::runtime_error("Saved entity missing after reopen");
        require(host->execute(arc::editor::host_select_entity_command{.entity = entity->entity}));
        const auto check_authoring = [&]
        {
            const auto selected = host->selected_entity_snapshot();
            if (selected.project_components.size() != 1 ||
                selected.project_components.front().values_json.find("\"health\":73") == std::string::npos)
                throw std::runtime_error("Inspector did not preserve the authored value 73");
        };
        check_authoring();
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            std::cerr << "Offline acceptance: Play " << repeat + 1 << '\n';
            require(host->execute(arc::editor::host_runtime_resume_command{}));
            require(host->execute(arc::editor::host_runtime_pause_command{}));
            require(host->execute(arc::editor::host_runtime_step_command{.ticks = 1}));
            if (host->runtime_snapshot().state != arc::editor::host_runtime_state::paused)
                throw std::runtime_error("Project fixed-step system faulted during Play");
            require(host->execute(arc::editor::host_runtime_stop_command{}));
            check_authoring();
        }
        std::cout << "ARC offline Inspector save/reopen and repeat Play passed\n";
        std::cerr << "Offline acceptance: shutting down\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
