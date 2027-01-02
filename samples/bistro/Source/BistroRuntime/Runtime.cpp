#include <arc/project/runtime_application.h>
#include <arc/scene/runtime_scene.h>
#include "BistroRuntime.reflection.h"
#include "Walkthrough.h"

namespace Bistro
{

void register_runtime(arc::project::packaged_game_registrations& registrations)
{
    registrations.materialize_scene = [](arc::framework::runtime_world& world,
                                         const arc::project::packaged_scene_payload& scene,
                                         arc::scene::cooked_scene_mesh_bindings& bindings)
    {
        arc::scene::runtime_scene_registry project_components;
        if (!Bistro::generated::register_scene_components(project_components))
            return arc::project::project_status::failure({.code = arc::project::project_error_code::invalid_scene,
                                                          .field = "components",
                                                          .message = "Project scene component registration failed"});
        const auto error =
            arc::scene::materialize_cooked_scene(world.entities(), scene.bytes, project_components, &bindings);
        if (!error.empty())
            return arc::project::project_status::failure(
                {.code = arc::project::project_error_code::invalid_scene,
                 .field = "startupScenes",
                 .message = "Startup scene " + arc::assets::to_string(scene.guid) + ": " + error});
        if (!install_walkthrough(world))
            return arc::project::project_status::failure({.code = arc::project::project_error_code::invalid_scene,
                                                          .field = "systems",
                                                          .message = "Cannot install Bistro walkthrough systems"});
        return arc::project::project_status::success();
    };
}

} // namespace Bistro
