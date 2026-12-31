#include <arc/project/project_module.h>
#include "BistroRuntime.reflection.h"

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

const arc::project::game_module_descriptor_v1 descriptor{
    .engine_version = "0.1.0",
    .project_guid = "2a2e1d64-0256-4810-9c36-c33cf406871a",
    .module_id = "Bistro.editor",
    .kind = arc::project::game_module_kind_v1::editor,
    .components = Bistro::generated::components.data(),
    .component_count = std::size(Bistro::generated::components),
    .start = start,
    .prepare_reload = prepare_reload,
    .stop = stop,
};
} // namespace

extern "C" ARC_PROJECT_MODULE_EXPORT const arc::project::game_module_descriptor_v1* arc_query_game_module_v1()
{
    return &descriptor;
}
