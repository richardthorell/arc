#include <arc/physics/backend.h>

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <numbers>
#include <type_traits>

namespace arc::physics
{
namespace
{
std::mutex context_mutex;
std::atomic<std::uint64_t> next_resource{1};

struct jolt_context
{
    jolt_context()
    {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory;
        JPH::RegisterTypes();
    }
    ~jolt_context()
    {
        std::lock_guard lock(context_mutex);
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
};
std::weak_ptr<jolt_context> active_context;

bool finite(const math::vector3f& value)
{
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}
bool valid_pose(const body_pose& value)
{
    float length{};
    for (std::size_t i = 0; i < 4; ++i)
        length += value.rotation[i] * value.rotation[i];
    return finite(value.position) && std::isfinite(length) && length > 1.0e-12f;
}
JPH::Vec3 vector(const math::vector3f& value)
{
    return {value[0], value[1], value[2]};
}
math::vector3f vector(JPH::Vec3Arg value)
{
    return {value.GetX(), value.GetY(), value.GetZ()};
}
JPH::Quat rotation(const body_pose& value)
{
    return JPH::Quat(value.rotation[0], value.rotation[1], value.rotation[2], value.rotation[3]).Normalized();
}

class broad_layers final : public JPH::BroadPhaseLayerInterface
{
public:
    JPH::uint GetNumBroadPhaseLayers() const override
    {
        return 1;
    }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer) const override
    {
        return JPH::BroadPhaseLayer{0};
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override
    {
        return "static";
    }
#endif
};
class object_layers final : public JPH::ObjectLayerPairFilter
{
public:
    bool ShouldCollide(JPH::ObjectLayer first, JPH::ObjectLayer second) const override
    {
        return first != 0 || second != 0;
    }
};
class broad_filter final : public JPH::ObjectVsBroadPhaseLayerFilter
{
public:
    bool ShouldCollide(JPH::ObjectLayer object, JPH::BroadPhaseLayer) const override
    {
        return object != 0;
    }
};

class jolt_world final : public world
{
    struct character_record
    {
        std::unique_ptr<JPH::CharacterVirtual> character;
        character_config config;
        character_input input;
        math::vector3f previous{};
        bool suspended{};
    };

public:
    jolt_world(std::shared_ptr<jolt_context> context, const backend_config& limits, const world_config& config)
        : context_(std::move(context)), config_(config), temporary_(16 * 1024 * 1024), jobs_(1024)
    {
        system_.Init(limits.max_bodies, 0, limits.max_body_pairs, limits.max_contact_constraints, layers_,
                     broad_filter_, object_filter_);
        system_.SetGravity({0.0f, -config.gravity, 0.0f});
    }
    ~jolt_world() override
    {
        characters_.clear();
        for (const auto& [_, body] : bodies_)
        {
            system_.GetBodyInterface().RemoveBody(body);
            system_.GetBodyInterface().DestroyBody(body);
        }
    }

    world_result<shape_handle> create_shape(const collision_shape& shape) override
    {
        body_definition definition;
        definition.shape = shape;
        if (validate(definition) != validation_error::none)
            return world_result<shape_handle>::failure("Invalid primitive collision dimensions");
        auto created = std::visit(
            [](const auto& value) -> JPH::Shape::ShapeResult
            {
                using type = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<type, sphere_shape>)
                    return JPH::SphereShapeSettings(value.radius).Create();
                else if constexpr (std::is_same_v<type, capsule_shape>)
                    return JPH::CapsuleShapeSettings(value.half_height, value.radius).Create();
                else
                    return JPH::BoxShapeSettings(
                               vector(value.half_extents),
                               std::min({0.05f, value.half_extents[0], value.half_extents[1], value.half_extents[2]}) *
                                   0.5f)
                        .Create();
            },
            shape);
        return retain_shape(created);
    }
    world_result<shape_handle> create_mesh_shape(std::span<const math::vector3f> vertices,
                                                 std::span<const std::uint32_t> indices) override
    {
        if (vertices.empty() || vertices.size() > 16'000'000 || indices.empty() || indices.size() % 3 != 0 ||
            indices.size() > 48'000'000)
            return world_result<shape_handle>::failure("Invalid static collision mesh size");
        JPH::VertexList points;
        points.reserve(vertices.size());
        for (const auto& point : vertices)
        {
            if (!finite(point)) return world_result<shape_handle>::failure("Non-finite collision vertex");
            points.emplace_back(point[0], point[1], point[2]);
        }
        JPH::IndexedTriangleList triangles;
        triangles.reserve(indices.size() / 3);
        for (std::size_t i = 0; i < indices.size(); i += 3)
        {
            if (indices[i] >= vertices.size() || indices[i + 1] >= vertices.size() || indices[i + 2] >= vertices.size())
                return world_result<shape_handle>::failure("Collision mesh index is out of bounds");
            triangles.emplace_back(indices[i], indices[i + 1], indices[i + 2]);
        }
        return retain_shape(JPH::MeshShapeSettings(std::move(points), std::move(triangles)).Create());
    }
    bool destroy_shape(shape_handle handle) override
    {
        return shapes_.erase(handle.value()) != 0;
    }
    world_result<body_handle> create_static_body(shape_handle shape, const body_pose& pose) override
    {
        const auto found = shapes_.find(shape.value());
        if (found == shapes_.end() || !valid_pose(pose))
            return world_result<body_handle>::failure("Unknown shape or invalid body pose");
        const auto id = system_.GetBodyInterface().CreateAndAddBody(
            JPH::BodyCreationSettings(found->second, JPH::RVec3(vector(pose.position)), rotation(pose),
                                      JPH::EMotionType::Static, 0),
            JPH::EActivation::DontActivate);
        if (id.IsInvalid()) return world_result<body_handle>::failure("Physics body capacity exhausted");
        const body_handle handle{next_resource.fetch_add(1)};
        bodies_.emplace(handle.value(), id);
        return world_result<body_handle>::success(handle);
    }
    bool destroy_body(body_handle handle) override
    {
        const auto found = bodies_.find(handle.value());
        if (found == bodies_.end()) return false;
        system_.GetBodyInterface().RemoveBody(found->second);
        system_.GetBodyInterface().DestroyBody(found->second);
        bodies_.erase(found);
        return true;
    }
    bool set_body_pose(body_handle handle, const body_pose& pose) override
    {
        const auto found = bodies_.find(handle.value());
        if (found == bodies_.end() || !valid_pose(pose)) return false;
        system_.GetBodyInterface().SetPositionAndRotation(found->second, JPH::RVec3(vector(pose.position)),
                                                          rotation(pose), JPH::EActivation::DontActivate);
        return true;
    }
    world_result<character_handle> create_character(const character_config& config,
                                                    const math::vector3f& position) override
    {
        if (!finite(position) || !std::isfinite(config.height) || !std::isfinite(config.radius) ||
            config.radius <= 0.0f || config.height <= 2.0f * config.radius ||
            !std::isfinite(config.max_slope_degrees) || config.max_slope_degrees <= 0.0f ||
            config.max_slope_degrees >= 90.0f || !std::isfinite(config.step_height) || config.step_height < 0.0f ||
            !std::isfinite(config.ground_snap_distance) || config.ground_snap_distance < 0.0f ||
            !std::isfinite(config.jump_speed) || config.jump_speed < 0.0f)
            return world_result<character_handle>::failure("Invalid capsule character settings");
        auto capsule = JPH::CapsuleShapeSettings(config.height * 0.5f - config.radius, config.radius).Create();
        if (capsule.HasError()) return world_result<character_handle>::failure(capsule.GetError().c_str());
        auto shape = JPH::RotatedTranslatedShapeSettings({0.0f, config.height * 0.5f, 0.0f}, JPH::Quat::sIdentity(),
                                                         capsule.Get())
                         .Create();
        if (shape.HasError()) return world_result<character_handle>::failure(shape.GetError().c_str());
        JPH::CharacterVirtualSettings settings;
        settings.mShape = shape.Get();
        settings.mMaxSlopeAngle = config.max_slope_degrees * std::numbers::pi_v<float> / 180.0f;
        settings.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -config.radius);
        settings.mEnhancedInternalEdgeRemoval = true;
        character_record record;
        record.config = config;
        record.previous = position;
        record.character = std::make_unique<JPH::CharacterVirtual>(&settings, JPH::RVec3(vector(position)),
                                                                   JPH::Quat::sIdentity(), 0, &system_);
        refresh(*record.character);
        if (penetrating(*record.character))
            return world_result<character_handle>::failure("Character spawn overlaps static collision");
        const character_handle handle{next_resource.fetch_add(1)};
        characters_.emplace(handle.value(), std::move(record));
        return world_result<character_handle>::success(handle);
    }
    bool destroy_character(character_handle handle) override
    {
        return characters_.erase(handle.value()) != 0;
    }
    bool set_character_input(character_handle handle, const character_input& input) override
    {
        const auto found = characters_.find(handle.value());
        if (found == characters_.end() || !finite(input.horizontal_velocity)) return false;
        auto& record = found->second;
        record.input.horizontal_velocity = paused_ ? math::vector3f{} : input.horizontal_velocity;
        record.input.horizontal_velocity[1] = 0.0f;
        record.input.jump = !paused_ && (record.input.jump || input.jump);
        return true;
    }
    bool teleport_character(character_handle handle, const math::vector3f& position) override
    {
        const auto found = characters_.find(handle.value());
        if (found == characters_.end() || !finite(position)) return false;
        auto& record = found->second;
        const auto previous = record.character->GetPosition();
        record.character->SetPosition(JPH::RVec3(vector(position)));
        refresh(*record.character);
        if (penetrating(*record.character))
        {
            record.character->SetPosition(previous);
            refresh(*record.character);
            return false;
        }
        record.character->SetLinearVelocity(JPH::Vec3::sZero());
        record.previous = position;
        record.input = {};
        return true;
    }
    bool suspend_character(character_handle handle, bool suspended) override
    {
        const auto found = characters_.find(handle.value());
        if (found == characters_.end()) return false;
        auto& record = found->second;
        record.suspended = suspended;
        record.input = {};
        record.character->SetLinearVelocity(JPH::Vec3::sZero());
        record.previous = vector(JPH::Vec3(record.character->GetPosition()));
        return true;
    }
    std::optional<character_state> character(character_handle handle) const override
    {
        const auto found = characters_.find(handle.value());
        if (found == characters_.end()) return std::nullopt;
        const auto& record = found->second;
        const auto& value = *record.character;
        return character_state{.previous_position = record.previous,
                               .position = vector(JPH::Vec3(value.GetPosition())),
                               .velocity = vector(value.GetLinearVelocity()),
                               .ground_normal = vector(value.GetGroundNormal()),
                               .grounded = value.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround};
    }
    void clear_inputs() override
    {
        for (auto& [_, record] : characters_)
            record.input = {};
    }
    void set_paused(bool paused) override
    {
        paused_ = paused;
        accumulated_ = 0.0;
        clear_inputs();
        for (auto& [_, record] : characters_)
            record.previous = vector(JPH::Vec3(record.character->GetPosition()));
    }
    world_result<advance_result> advance(double elapsed) override
    {
        if (!std::isfinite(elapsed) || elapsed < 0.0)
            return world_result<advance_result>::failure("Physics elapsed time must be finite and nonnegative");
        advance_result result;
        if (paused_) return world_result<advance_result>::success(result);
        const double maximum = config_.fixed_step_seconds * config_.max_catch_up_steps;
        result.dropped_seconds = std::max(0.0, elapsed - maximum);
        accumulated_ += std::min(elapsed, maximum);
        while (accumulated_ + 1.0e-10 >= config_.fixed_step_seconds && result.steps < config_.max_catch_up_steps)
        {
            const float delta = static_cast<float>(config_.fixed_step_seconds);
            if (system_.Update(delta, 1, &temporary_, &jobs_) != JPH::EPhysicsUpdateError::None)
                return world_result<advance_result>::failure("Physics constraint capacity exhausted");
            for (auto& [_, record] : characters_)
            {
                if (record.suspended) continue;
                auto& value = *record.character;
                record.previous = vector(JPH::Vec3(value.GetPosition()));
                value.UpdateGroundVelocity();
                float vertical = value.GetLinearVelocity().GetY();
                const bool grounded = value.GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
                if (grounded && vertical < 0.1f) vertical = record.input.jump ? record.config.jump_speed : 0.0f;
                record.input.jump = false;
                vertical -= config_.gravity * delta;
                value.SetLinearVelocity(
                    {record.input.horizontal_velocity[0], vertical, record.input.horizontal_velocity[2]});
                JPH::CharacterVirtual::ExtendedUpdateSettings settings;
                settings.mWalkStairsStepUp = {0.0f, record.config.step_height, 0.0f};
                settings.mStickToFloorStepDown = {0.0f, -record.config.ground_snap_distance, 0.0f};
                value.ExtendedUpdate(delta, system_.GetGravity(), settings, system_.GetDefaultBroadPhaseLayerFilter(1),
                                     system_.GetDefaultLayerFilter(1), {}, {}, temporary_);
            }
            accumulated_ = std::max(0.0, accumulated_ - config_.fixed_step_seconds);
            ++result.steps;
        }
        result.interpolation = accumulated_ / config_.fixed_step_seconds;
        return world_result<advance_result>::success(result);
    }

private:
    static bool penetrating(const JPH::CharacterVirtual& character)
    {
        return std::ranges::any_of(character.GetActiveContacts(), [&](const auto& contact)
                                   { return contact.mDistance < -character.GetCharacterPadding() - 0.01f; });
    }
    world_result<shape_handle> retain_shape(const JPH::Shape::ShapeResult& shape)
    {
        if (shape.HasError()) return world_result<shape_handle>::failure(shape.GetError().c_str());
        const shape_handle handle{next_resource.fetch_add(1)};
        shapes_.emplace(handle.value(), shape.Get());
        return world_result<shape_handle>::success(handle);
    }
    void refresh(JPH::CharacterVirtual& character)
    {
        character.RefreshContacts(system_.GetDefaultBroadPhaseLayerFilter(1), system_.GetDefaultLayerFilter(1), {}, {},
                                  temporary_);
    }
    // Context must outlive every Jolt allocation, including the world's internals.
    std::shared_ptr<jolt_context> context_;
    world_config config_;
    broad_layers layers_;
    broad_filter broad_filter_;
    object_layers object_filter_;
    JPH::TempAllocatorImpl temporary_;
    JPH::JobSystemSingleThreaded jobs_;
    JPH::PhysicsSystem system_;
    std::map<std::uint64_t, JPH::RefConst<JPH::Shape>> shapes_;
    std::map<std::uint64_t, JPH::BodyID> bodies_;
    std::map<std::uint64_t, character_record> characters_;
    double accumulated_{};
    bool paused_{};
};

class jolt_backend final : public backend
{
public:
    jolt_backend(std::shared_ptr<jolt_context> context, backend_config config)
        : context_(std::move(context)), config_(config)
    {
    }
    std::string_view name() const noexcept override
    {
        return "Jolt";
    }
    bool initialized() const noexcept override
    {
        return true;
    }
    world_result<world_ptr> create_world(const world_config& config) override
    {
        if (!std::isfinite(config.fixed_step_seconds) || config.fixed_step_seconds < 1.0e-4 ||
            config.fixed_step_seconds > 0.1 || config.max_catch_up_steps == 0 || config.max_catch_up_steps > 120 ||
            !std::isfinite(config.gravity) || config.gravity < 0.0f)
            return world_result<world_ptr>::failure("Invalid physics world clock or gravity");
        return world_result<world_ptr>::success(std::make_unique<jolt_world>(context_, config_, config));
    }

private:
    std::shared_ptr<jolt_context> context_;
    backend_config config_;
};
} // namespace

backend_ptr create_jolt_backend(const backend_config& config)
{
    if (config.max_bodies == 0 || config.max_bodies > 1'000'000 || config.max_body_pairs == 0 ||
        config.max_contact_constraints == 0)
        return {};
    std::shared_ptr<jolt_context> context;
    {
        std::lock_guard lock(context_mutex);
        context = active_context.lock();
        if (!context)
        {
            if (JPH::Factory::sInstance != nullptr) return {};
            context = std::make_shared<jolt_context>();
            active_context = context;
        }
    }
    return std::make_unique<jolt_backend>(std::move(context), config);
}
} // namespace arc::physics
