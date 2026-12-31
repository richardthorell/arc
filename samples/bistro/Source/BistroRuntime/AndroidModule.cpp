#include <arc/project/project_module.h>
#include <arc/project/runtime_application.h>
#include "BistroRuntime.reflection.h"

#include <memory>

namespace Bistro
{
void register_runtime(arc::project::packaged_game_registrations& registrations);
}

namespace
{
std::unique_ptr<arc::project::packaged_game_registrations> registrations;

bool start(const arc::project::game_module_host_v1* host)
{
    if (!host || host->abi_version != arc::project::game_module_abi_version) return false;
    registrations = std::make_unique<arc::project::packaged_game_registrations>();
    Bistro::register_runtime(*registrations);
    if (host->log) host->log(host->user_data, "Bistro.runtime", "Android project runtime module started");
    return true;
}

void stop()
{
    registrations.reset();
}

const arc::project::game_module_descriptor_v1 descriptor{
    .engine_version = "0.1.0",
    .project_guid = "2a2e1d64-0256-4810-9c36-c33cf406871a",
    .module_id = "Bistro.runtime",
    .kind = arc::project::game_module_kind_v1::runtime,
    .components = Bistro::generated::components.data(),
    .component_count = Bistro::generated::components.size(),
    .start = start,
    .stop = stop,
};
} // namespace

extern "C" ARC_PROJECT_MODULE_EXPORT const arc::project::game_module_descriptor_v1* arc_query_game_module_v1()
{
    return &descriptor;
}
