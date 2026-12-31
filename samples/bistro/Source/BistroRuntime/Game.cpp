#include <arc/platform/windows/packaged_client.h>

#ifndef ARC_GAME_BUILD_CONFIGURATION
#error "CMake must define ARC_GAME_BUILD_CONFIGURATION for packaged client validation"
#endif

namespace Bistro
{
void register_runtime(arc::project::packaged_game_registrations& registrations);
}

namespace arc::platform::windows
{

packaged_client_definition configure_packaged_client()
{
    packaged_client_definition client;
    client.expected = {.engine_version = "0.1.0",
                       .sdk_version = "0.1.0",
                       .architecture = "x86_64",
                       .renderer = "vulkan",
                       .configuration = ARC_GAME_BUILD_CONFIGURATION,
                       .project_guid = "2a2e1d64-0256-4810-9c36-c33cf406871a"};
    client.config.title = "Bistro";
    client.config.relative_mouse = true;
    Bistro::register_runtime(client.registrations);
    return client;
}

} // namespace arc::platform::windows
