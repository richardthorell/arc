#pragma once

#include <arc/core/result.h>
#include <arc/physics/physics.h>

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace arc::physics
{
struct character_handle_tag;
using character_handle = handle<character_handle_tag>;

template <typename T> using world_result = core::result<T, std::string>;

struct world_config
{
    double fixed_step_seconds{1.0 / 60.0};
    std::uint32_t max_catch_up_steps{8};
    float gravity{9.81f};
};

struct body_pose
{
    math::vector3f position{};
    math::quaternion<float> rotation{};
};

struct character_config
{
    float height{1.8f};
    float radius{0.3f};
    float max_slope_degrees{45.0f};
    float step_height{0.3f};
    float ground_snap_distance{0.3f};
    float jump_speed{5.0f};
};

struct character_input
{
    math::vector3f horizontal_velocity{};
    bool jump{};
};

struct character_state
{
    // Positions are at the capsule's feet. Interpolate previous -> current
    // using advance_result::interpolation for the presentation camera.
    math::vector3f previous_position{};
    math::vector3f position{};
    math::vector3f velocity{};
    math::vector3f ground_normal{};
    bool grounded{};
};

struct [[nodiscard]] advance_result
{
    std::uint32_t steps{};
    double interpolation{};
    double dropped_seconds{};
};

/** Caller-serialized world: reads, mutations and destruction must not overlap.
 * Ownership may transfer between threads while idle. Handles belong to exactly
 * one world and never alias a deleted resource. Shapes may be released after
 * body creation; bodies retain their geometry. A world retains backend
 * initialization until cleanup.
 */
class world
{
public:
    virtual ~world() = default;
    [[nodiscard]] virtual world_result<shape_handle> create_shape(const collision_shape& shape) = 0;
    [[nodiscard]] virtual world_result<shape_handle> create_mesh_shape(std::span<const math::vector3f> vertices,
                                                                       std::span<const std::uint32_t> indices) = 0;
    virtual bool destroy_shape(shape_handle shape) = 0;
    [[nodiscard]] virtual world_result<body_handle> create_static_body(shape_handle shape, const body_pose& pose) = 0;
    virtual bool destroy_body(body_handle body) = 0;
    virtual bool set_body_pose(body_handle body, const body_pose& pose) = 0;
    [[nodiscard]] virtual world_result<character_handle> create_character(const character_config& config,
                                                                          const math::vector3f& feet_position) = 0;
    virtual bool destroy_character(character_handle character) = 0;
    virtual bool set_character_input(character_handle character, const character_input& input) = 0;
    // Reject overlapping destinations without changing the previous pose or input.
    // Accepted teleports clear velocity, pending jump and interpolation history.
    virtual bool teleport_character(character_handle character, const math::vector3f& feet_position) = 0;
    // Used by transform-authority leases and collision-safe free-flight transitions.
    // Both transitions clear velocity, pending input and interpolation history.
    virtual bool suspend_character(character_handle character, bool suspended) = 0;
    [[nodiscard]] virtual std::optional<character_state> character(character_handle character) const = 0;
    virtual void clear_inputs() = 0;
    virtual void set_paused(bool paused) = 0;
    [[nodiscard]] virtual world_result<advance_result> advance(double elapsed_seconds) = 0;
};

using world_ptr = std::unique_ptr<world>;
} // namespace arc::physics
