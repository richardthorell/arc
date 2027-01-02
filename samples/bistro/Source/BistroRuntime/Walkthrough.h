#pragma once

#include <arc/ecs/system.h>
#include <arc/framework/runtime_world.h>

namespace Bistro
{
void step_walkthrough(arc::ecs::system_context& context);
void present_walkthrough(arc::ecs::system_context& context);
bool install_walkthrough(arc::framework::runtime_world& world);
} // namespace Bistro
