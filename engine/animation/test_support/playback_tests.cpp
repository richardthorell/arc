#include <arc/animation/animation.h>

#include <cmath>
#include <limits>

int main()
{
    using namespace arc;
    using namespace animation;
    const auto near = [](float a, float b) { return std::abs(a - b) < 0.0001F; };
    skeleton_definition skeleton{
        .joints = {{"root"}, {"hand", 0, {.translation = {0, 1, 0}}}},
        .inverse_bind_matrices = {math::identity<float, 4>(), math::translation(0.0F, -1.0F, 0.0F)}};
    animation_clip_definition idle{.name = "idle", .duration_seconds = 1, .looping = true};
    animation_clip_definition move{.name = "move",
                                   .duration_seconds = 1,
                                   .looping = true,
                                   .tracks = {{.joint = 0, .translations = {{0, {2, 0, 0}}, {1, {4, 0, 0}}}}},
                                   .events = {{0, "wrap"}, {0.25F, "step"}, {0.75F, "step"}}};
    animation_runtime runtime;
    const auto rig = runtime.add_skeleton(skeleton);
    const auto rest = runtime.add_clip(rig, idle), walk = runtime.add_clip(rig, move);
    const auto a = runtime.create_instance(rig, rest), b = runtime.create_instance(rig, rest);
    if (!a || !b || !runtime.transition_to(a, walk, 0.5F)) return 1;
    if (!runtime.update_instance(a, 0.25F) || !near(runtime.pose(a)->model_transforms[0].translation[0], 1.25F) ||
        !near(runtime.pose(b)->model_transforms[0].translation[0], 0))
        return 2;
    if (runtime.events(a).size() != 1 || runtime.events(a)[0].name != "step" || runtime.events(a)[0].occurrences != 1)
        return 3;
    if (!runtime.update_instance(a, 0.25F) || !near(runtime.pose(a)->model_transforms[0].translation[0], 3)) return 4;
    if (!runtime.events(a).empty() || runtime.remove_clip(walk)) return 5;
    if (!runtime.update_instance(a, 2.5F) || !near(runtime.time_seconds(a), 0)) return 6;
    const auto events = runtime.events(a);
    if (events.size() != 3 || events[0].occurrences != 3 || events[1].occurrences != 2 || events[2].occurrences != 3)
        return 7;
    if (!runtime.evaluate_instance(a, 0.75F) || !runtime.events(a).empty()) return 8;
    std::vector<math::matrix4f> palette(2);
    if (!build_skinning_matrices(runtime.skinning_pose(a), palette) || !near(palette[1](0, 3), 3.5F) ||
        !near(palette[1](1, 3), 0))
        return 9;
    if (!near(joint_matrix(runtime.pose(a)->model_transforms[1])(1, 3), 1)) return 10;
    if (runtime.transition_to(a, walk, -1) || runtime.update_instance(a, std::numeric_limits<float>::infinity()))
        return 11;
    if (!runtime.transition_to(a, rest, 1) || !runtime.update_instance(a, 0.5F) ||
        !near(runtime.pose(a)->model_transforms[0].translation[0], 1.75F))
        return 12;
    // Interrupt a fade from the last published result, not from either source clip's zero pose.
    if (!runtime.transition_to(a, walk, 1) || !runtime.update_instance(a, 0) ||
        !near(runtime.pose(a)->model_transforms[0].translation[0], 1.75F))
        return 13;
    if (!runtime.reset_instance(a) || !runtime.events(a).empty() ||
        !near(runtime.pose(a)->model_transforms[0].translation[0], 2))
        return 14;
    auto invalid = move;
    invalid.events.push_back({1, "duplicate wrap"});
    if (validate(invalid, skeleton) != validation_error::invalid_event) return 15;
    animation_clip_definition action = move;
    action.name = "action";
    action.looping = false;
    action.events = {{1, "done"}};
    const auto attack = runtime.add_clip(rig, action);
    if (!runtime.set_clip(a, attack) || !runtime.update_instance(a, 3) || runtime.events(a).size() != 1) return 16;
    if (!runtime.update_instance(a, 3) || !runtime.events(a).empty() || !near(runtime.time_seconds(a), 1)) return 17;
    if (!runtime.destroy_instance(a) || runtime.pose(a) || !runtime.events(a).empty() || runtime.update_instance(a, 1))
        return 18;
    if (!runtime.destroy_instance(b) || !runtime.remove_clip(rest) || !runtime.remove_clip(walk) ||
        !runtime.remove_clip(attack) || !runtime.remove_skeleton(rig))
        return 19;
    return 0;
}
