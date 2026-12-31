#pragma once

#include <arc/input/input.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace arc::project
{

inline constexpr std::uint32_t input_config_version = 1;

struct input_action_config
{
    std::string name;
    std::vector<input::input_binding> bindings;
};

struct input_axis_binding_config
{
    input::input_binding binding;
    float contribution{1.0f};
};

struct input_axis_config
{
    std::string name;
    std::vector<input_axis_binding_config> bindings;
};

struct input_axis2d_binding_config
{
    input::input_binding binding;
    math::vector2f contribution{};
};

struct input_axis2d_config
{
    std::string name;
    std::vector<input_axis2d_binding_config> bindings;
};

struct input_context_config
{
    std::string name;
    int priority{};
    bool enabled{true};
    std::vector<input_action_config> actions;
    std::vector<input_axis_config> axes;
    std::vector<input_axis2d_config> axes2d;
};

struct input_config
{
    std::uint32_t version{input_config_version};
    std::vector<input_context_config> contexts;
};

struct [[nodiscard]] input_config_load_result
{
    bool succeeded{};
    input_config config;
    std::string error;
};

struct [[nodiscard]] input_config_save_result
{
    bool succeeded{};
    std::string error;
};

struct [[nodiscard]] input_config_apply_result
{
    bool succeeded{};
    std::string error;
};

/** Load the project semantic input mapping stored in Config/Input.json. */
[[nodiscard]] input_config_load_result load_input_config(const std::filesystem::path& path);

/** Parse the same mapping from packaged or embedded project data. */
[[nodiscard]] input_config_load_result parse_input_config(std::string_view text);

/** Save the project mapping using ARC's deterministic canonical JSON schema. */
[[nodiscard]] input_config_save_result save_input_config(const input_config& config, const std::filesystem::path& path);

/** Apply one project mapping to a player in ARC's runtime-owned input system. */
[[nodiscard]] input_config_apply_result apply_input_config(const input_config& config, input::input_system& system,
                                                           input::player_id player = 0);

/** Return unique semantic action names in deterministic config order. */
[[nodiscard]] std::vector<std::string> input_action_names(const input_config& config);

} // namespace arc::project
