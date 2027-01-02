#include <arc/project/project_module.h>
#include "BistroRuntime.reflection.h"
#include "Walkthrough.h"

namespace
{
bool start(const arc::project::game_module_host_v1* host)
{
    if (host->log) host->log(host->user_data, "Bistro.editor", "Project editor module started");
    return true;
}
bool prepare_reload()
{
    return true;
}
void stop() {}

bool step(void*, arc::project::game_system_context_v1* context)
{
    if (!context || !context->native_context) return false;
    Bistro::step_walkthrough(*static_cast<arc::ecs::system_context*>(context->native_context));
    return true;
}
bool present(void*, arc::project::game_system_context_v1* context)
{
    if (!context || !context->native_context) return false;
    Bistro::present_walkthrough(*static_cast<arc::ecs::system_context*>(context->native_context));
    return true;
}
const arc::project::game_system_descriptor_v1 movement{.phase = arc::project::game_system_phase_v1::movement,
                                                       .execute = step};
const arc::project::game_system_descriptor_v1 camera{
    .phase = arc::project::game_system_phase_v1::presentation_extraction, .execute = present};
const arc::project::game_registration_descriptor_v1 systems[]{
    {.stable_id = "bistro.walk", .name = "Bistro Walkthrough", .descriptor = &movement},
    {.stable_id = "bistro.camera", .name = "Bistro Camera and HUD", .descriptor = &camera},
};

const arc::project::game_module_descriptor_v1 descriptor{
    .engine_version = "0.1.0",
    .project_guid = "2a2e1d64-0256-4810-9c36-c33cf406871a",
    .module_id = "Bistro.editor",
    .kind = arc::project::game_module_kind_v1::editor,
    .components = Bistro::generated::components.data(),
    .component_count = std::size(Bistro::generated::components),
    .registrations = systems,
    .registration_count = std::size(systems),
    .start = start,
    .prepare_reload = prepare_reload,
    .stop = stop,
};
} // namespace

extern "C" ARC_PROJECT_MODULE_EXPORT const arc::project::game_module_descriptor_v1* arc_query_game_module_v1()
{
    return &descriptor;
}
