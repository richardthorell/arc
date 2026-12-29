#pragma once

#include <arc/project/runtime_animation_service.h>
#include <arc/project/runtime_content_service.h>
#include <arc/scene/components.h>
#include <arc/scene/transforms.h>

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace offline_fixture
{
inline constexpr arc::assets::asset_guid animation_rig_guid{0xce12000000004000ull, 0x8000000000000001ull};

inline void verify_animation_core(const arc::render::animated_mesh_asset& asset)
{
    using namespace arc;
    const auto require = [](bool condition, std::string_view invariant)
    {
        if (!condition) throw std::runtime_error("Packaged animation evaluation failed: " + std::string(invariant));
    };
    require(asset.skeleton.joints.size() == 2, "imported rig must contain two joints");
    require(asset.skeleton.joints[0].name == "root", "joint 0 must be the named root after topological remapping");
    require(asset.skeleton.joints[1].name == "hand", "joint 1 must be the named hand after topological remapping");
    require(asset.skeleton.joints[0].parent == animation::invalid_joint_index && asset.skeleton.joints[1].parent == 0,
            "hand hierarchy must reference root");
    require(std::abs(asset.skeleton.joints[1].bind_pose.translation[1] - 1.0F) < 0.0001F,
            "hand bind translation must survive import and cook");
    require(asset.clips.size() == 3 && asset.clips[0].name == "idle" && asset.clips[1].name == "move" &&
                asset.clips[2].name == "action",
            "imported clips must be idle, move and action");
    require(asset.mesh.skin_vertices.size() == asset.mesh.vertices.size(), "mesh must retain every skin influence");
    animation::animation_runtime runtime;
    const auto skeleton = runtime.add_skeleton(asset.skeleton);
    require(static_cast<bool>(skeleton), "register imported skeleton");
    std::array<animation::animation_clip_id, 3> clips;
    for (std::size_t index = 0; index < clips.size(); ++index)
    {
        clips[index] = runtime.add_clip(skeleton, asset.clips[index]);
        require(static_cast<bool>(clips[index]), "register imported clip " + asset.clips[index].name);
    }
    for (unsigned cycle = 0; cycle < 64; ++cycle)
    {
        const auto first = runtime.create_instance(skeleton, clips[0]),
                   second = runtime.create_instance(skeleton, clips[0]);
        require(first && second, "create independent instances");
        require(runtime.transition_to(first, clips[1], 0.25F), "transition first instance to move");
        require(runtime.update_instance(first, 0.5F) && runtime.update_instance(second, 0.25F),
                "advance independent instance times");
        require(runtime.events(first).size() == 1 && runtime.events(first)[0].name == "move-contact" &&
                    runtime.events(first)[0].occurrences == 1,
                "move contact must fire exactly once");
        const auto& a = runtime.pose(first)->model_transforms[1];
        const auto& b = runtime.pose(second)->model_transforms[1];
        require(std::abs(a.rotation[2] - b.rotation[2]) > 0.1F, "independent hand rotations must differ");
        std::array<math::matrix4f, 2> palette;
        require(animation::build_skinning_matrices(runtime.skinning_pose(first), palette), "build hand skin palette");
        std::vector<render::mesh_vertex> deformed(asset.mesh.vertices.size());
        require(render::skin_mesh_vertices(asset.mesh.vertices, asset.mesh.skin_vertices, palette, deformed),
                "skin imported mesh vertices");
        bool changed = false;
        for (std::size_t index = 0; index < deformed.size(); ++index)
            changed |= std::abs(deformed[index].position[0] - asset.mesh.vertices[index].position[0]) > 0.1F;
        require(changed, "hand palette must visibly deform the mesh");
        require(runtime.destroy_instance(first) && runtime.destroy_instance(second), "destroy both instances");
        require(!runtime.pose(first) && !runtime.pose(second), "destroyed instance handles must be stale");
    }
    for (auto clip : clips)
        require(runtime.remove_clip(clip), "release imported clip after all instances");
    require(runtime.remove_skeleton(skeleton), "release skeleton after all clips");
    std::cout << "ARC offline animation core verified: clips=3 instances=128 cycles=64 events=64\n";
}

inline bool install_animation(arc::framework::runtime_world& world)
{
    using namespace arc;
    struct state
    {
        std::array<ecs::entity, 2> actors;
        ecs::entity attachment;
        project::runtime_animation_service* service{};
        project::runtime_animation_asset_id asset;
        unsigned ticks{}, events{};
        bool loaded{}, rendered{};
    };
    auto value = std::make_shared<state>();
    auto& entities = world.entities();
    for (std::size_t index = 0; index < value->actors.size(); ++index)
    {
        const auto actor = entities.create();
        value->actors[index] = actor;
        entities.emplace<scene::name_component>(
            actor, scene::name_component{"Offline animated actor " + std::to_string(index)});
        entities.emplace<scene::transform_component>(actor).position = {-3.5F + 1.7F * static_cast<float>(index), 0,
                                                                        -1};
        entities.emplace<scene::skinned_mesh_renderer_component>(actor);
        entities.emplace<scene::bounds_component>(
            actor, scene::bounds_component{.local_bounds = {{-1.5F, -0.2F, -0.5F}, {1.5F, 2.5F, 0.5F}}});
    }
    value->attachment = entities.create();
    entities.emplace<scene::name_component>(value->attachment, scene::name_component{"Offline hand attachment"});
    entities.emplace<scene::transform_component>(value->attachment).scale = {0.12F, 0.12F, 0.12F};
    entities.emplace<scene::mesh_renderer_component>(value->attachment);
    entities.emplace<scene::bounds_component>(value->attachment,
                                              scene::bounds_component{.local_bounds = {{-1, -1, -1}, {1, 1, 1}}});
    world.on_stop(
        [value, id = world.id()]
        {
            if (!value->service || !value->rendered) return;
            for (auto entity : value->actors)
                static_cast<void>(value->service->unbind({id, entity}));
            const bool released = !value->service->available(id) || value->service->release_asset(value->asset);
            std::cout << "ARC offline animation stopped: instances=" << value->service->instance_count()
                      << " assets=" << value->service->asset_count() << " released=" << released << '\n';
        });
    return world.systems().add(
        {.name = "offline.animation",
         .phase = ecs::system_phase::abilities,
         .components = {ecs::writes<scene::skinned_mesh_renderer_component>(),
                        ecs::writes<scene::mesh_renderer_component>(), ecs::writes<scene::transform_component>(),
                        ecs::reads<scene::name_component>()},
         .exclusive_world_access = true,
         .execute = [value, id = world.id()](ecs::system_context& context)
         {
             const auto require = [](bool condition)
             {
                 if (!condition) throw std::runtime_error("Public SDK animation service acceptance failed");
             };
             if (!value->loaded)
             {
                 value->loaded = true;
                 auto* content = context.service<project::runtime_content_service>(project::runtime_content_service_id);
                 require(content != nullptr);
                 auto bytes = content->read_active_artifact(animation_rig_guid, assets::asset_types::imported_scene,
                                                            assets::artifact_schemas::animation, "animation");
                 if (!bytes) throw std::runtime_error(bytes.error().message);
                 auto decoded = render::decode_animation_asset(bytes.value());
                 if (!decoded) throw std::runtime_error(decoded.error());
                 verify_animation_core(decoded.value());
                 value->service =
                     context.service<project::runtime_animation_service>(project::runtime_animation_service_id);
                 require(value->service != nullptr);
                 if (!value->service->available(id)) return;
                 value->asset = value->service->register_asset(
                     id, std::move(decoded).value(),
                     {.name = "Offline purple rig", .base_color = {0.65F, 0.12F, 0.9F, 1}, .roughness = 0.6F});
                 require(static_cast<bool>(value->asset));
                 for (auto entity : value->actors)
                     require(value->service->bind({id, entity}, value->asset, "idle"));
                 require(value->service->seek({id, value->actors[1]}, 0.25F));
                 const auto& first =
                     std::as_const(context.owner()).get<scene::skinned_mesh_renderer_component>(value->actors[0]);
                 const auto& second =
                     std::as_const(context.owner()).get<scene::skinned_mesh_renderer_component>(value->actors[1]);
                 require(first.mesh == second.mesh && first.material == second.material &&
                         first.skin_matrices != second.skin_matrices);
                 scene::mesh_renderer_component attachment_mesh;
                 context.owner().view<scene::name_component, scene::mesh_renderer_component>().each(
                     [&](ecs::entity, const scene::name_component& name, const scene::mesh_renderer_component& mesh)
                     {
                         if (name.value == "Imported Textured Box") attachment_mesh = mesh;
                     });
                 require(attachment_mesh.mesh.valid());
                 attachment_mesh.material = first.material;
                 context.owner().get<scene::mesh_renderer_component>(value->attachment) = attachment_mesh;
                 value->rendered = true;
                 std::cout << "ARC offline animation GPU instances: sharedMesh=1 palettes=2 clips=3\n";
             }
             if (!value->rendered) return;
             const auto first = framework::runtime_entity{id, value->actors[0]},
                        second = framework::runtime_entity{id, value->actors[1]};
             ++value->ticks;
             if (value->ticks == 30)
             {
                 require(value->service->transition(first, "move", 0.25F));
                 std::cout << "ARC animation transition: actor=0 clip=move tick=30\n";
             }
             if (value->ticks == 60)
             {
                 require(value->service->transition(second, "action", 0.1F));
                 std::cout << "ARC animation transition: actor=1 clip=action tick=60\n";
             }
             if (value->ticks == 90)
             {
                 require(value->service->transition(first, "action", 0.2F));
                 std::cout << "ARC animation transition: actor=0 clip=action tick=90\n";
             }
             if (value->ticks == 150)
             {
                 require(value->service->transition(first, "idle", 0.2F));
                 require(value->service->transition(second, "idle", 0.3F));
             }
             require(value->service->update(id, context.fixed_delta_seconds()));
             for (auto entity : {first, second})
                 for (const auto& event : value->service->events(entity))
                 {
                     value->events += static_cast<unsigned>(event.occurrences);
                     std::cout << "ARC animation event: " << event.name << '\n';
                 }
             const auto socket = value->service->joint_model_matrix(first, "hand");
             require(socket.has_value());
             const auto& transform = std::as_const(context.owner()).get<scene::transform_component>(first.entity);
             const auto tip =
                 math::transform_point(math::matmul(scene::local_matrix(transform), *socket), math::vector3f{0, 1, 0});
             context.write<scene::transform_component>(value->attachment)->set_position(tip);
             if (value->ticks == 160)
             {
                 require(value->events >= 3 && value->service->instance_count() == 2);
                 std::cout << "ARC offline animation transitions verified: ticks=160 events=" << value->events
                           << " attachments=1 palettes=2\n";
             }
         }});
}
} // namespace offline_fixture
