#pragma once

#include "Shared.h"
#include <arc/project/project_module.h>
#include <charconv>
#include <iostream>
#include <string>
#include <string_view>

namespace offline_fixture
{
inline constexpr char component_id[] = "91d8467f81dc4f26a40f065463e82941";

inline bool visit(void* user, arc::project::game_entity_v1 entity, const char* json)
{
    auto& context = *static_cast<arc::project::game_system_context_v1*>(user);
    const std::string_view text{json ? json : ""};
    const auto key = text.find("\"health\":");
    if (key == std::string_view::npos) return false;
    float before{};
    const auto parsed = std::from_chars(text.data() + key + 9, text.data() + text.size(), before);
    if (parsed.ec != std::errc{} || before != 73.0F) return false;
    const auto after = fixed_step(before);
    const auto patch = "{\"health\":" + std::to_string(after) + "}";
    if (!context.patch_project_component_json(context.project_component_user_data, entity, component_id, patch.c_str()))
        return false;
    // Read the actual bridge result rather than merely reporting the calculation.
    const auto* actual = context.read_project_component_json(context.project_component_user_data, entity, component_id);
    if (!actual || std::string_view(actual).find("\"health\":63") == std::string_view::npos) return false;
    std::cout << "ARC offline editor value " << after << '\n';
    return true;
}

inline bool execute(void*, arc::project::game_system_context_v1* context)
{
    return context && context->for_each_project_component && context->patch_project_component_json &&
           context->read_project_component_json &&
           context->for_each_project_component(context->project_component_user_data, component_id, context, visit);
}

inline constexpr arc::project::game_system_component_access_v1 accesses[]{
    {component_id, arc::project::game_system_component_access_mode_v1::write}};
inline constexpr arc::project::game_system_descriptor_v1 system{
    .phase = arc::project::game_system_phase_v1::gameplay_commands,
    .component_accesses = accesses,
    .component_access_count = 1,
    .execute = execute};
inline constexpr arc::project::game_registration_descriptor_v1 registrations[]{
    {arc::project::game_registration_kind_v1::ecs_system, "offline.fixed-step", "Offline fixed-step fixture", &system}};
} // namespace offline_fixture
