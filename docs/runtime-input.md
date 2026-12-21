# Runtime input routing

Platform hosts send keyboard, pointer and focus events to `framework::runtime::dispatch`.
Project UI can intercept them before module/application callbacks and before they
enter the scheduled input stream:

```cpp
const auto token = runtime.push_input_interceptor(
    [&ui](const arc::framework::event& event) { return ui.handle_event(event); });
world.on_stop([&runtime, token] { (void)runtime.remove_input_interceptor(token); });
```

Return `true` for a consumed input event. The most recently pushed live scope is
the only interceptor called; it is responsible for routing within its UI tree.
Removing that scope restores the previous one. Removing an older scope leaves
the active scope unchanged. This supports both candidate-scene rollback and
successful replacement followed by old-world cleanup. Shutdown removes all
registrations. Tokens must belong to the runtime that issued them.

Install and remove scopes on the runtime thread outside scheduled work. The
callback may pause/resume simulation or request stop, but must not reenter
dispatch, advance or shutdown. Callback-time scope mutation is rejected. Resize,
focus and close events are observable lifecycle notifications and cannot be
consumed. Routing continues while simulation is paused; no fixed tick is needed
to operate a pause menu. This is the routing boundary, not a UI widget system.

The first button/key press assigns ownership to UI or world until release.
Windows captures the pointer while any mouse button is held, so releases outside
the client still arrive. Losing capture sends the non-consumable
`pointer_capture_lost` event and a routed `pointer_cancel` command. It cancels
pending mouse-button actions and ownership without changing keyboard focus.
UI should cancel its gesture; fixed gameplay should clear held pointer state.
Physical polling remains independent of this cancellation.
The project-module ABI exposes the same command as
`game_input_kind_v1::pointer_cancel`, appended without changing existing enum
values or command layout. Flow releases its mapped mouse buttons on cancellation
while preserving held keyboard actions.

Moving outside the UI cannot leak a consumed click's release into gameplay, and
moving over UI cannot suppress release of a world-owned control. Ownership
survives scope changes. Duplicate downs and OS repeats do not create additional
simulation presses; unmatched releases are ignored. Module/application callbacks
can still observe world-owned OS repeats with the event's `repeat` flag.

## Fixed gameplay and presentation

Consume `system_context::input().commands` in a fixed system, normally in the
input or gameplay-commands phase. Commands are ordered edges:

- Frames without a fixed tick retain world input for the next tick, including
  multiple complete press/release pairs between ticks.
- The first fixed tick receives those edges in every world and fixed phase.
  Later catch-up or single-step ticks receive an empty command span.
- Presentation receives only the current outer frame's new commands once. It
  does not replay the fixed backlog on frames without ticks.
- Focus loss cancels queued world actions and releases physical input. A focus
  command with `value == 0` tells gameplay to clear its own held state. Controls
  are ignored while unfocused; focus regain requires a fresh press.

A game maintains held state from pressed/released/focus commands, and emits
one semantic action for each relevant press. Consume actions in one owning
system: snapshots are shared observations, not destructive queues. Revision is
an input-batch identifier; an empty later tick may have the same revision.
Do not retain command spans beyond the system callback or synthesize another
press from held state on a catch-up tick.

`runtime.input()` and `input_player` expose physical device/frame polling. They
are independent of this UI-routed stream and are not a substitute for routed
fixed-tick actions. Gamepad polling and the broader semantic action lifecycle
work in issue #465 are outside this change.

## Pointer coordinates and world targets

Framework pointer coordinates are physical client-surface pixels with a
top-left origin and downward Y. Windows wheel events are converted from desktop
to client coordinates. Divide by the viewport DPI scale before passing them to
the logical-coordinate [camera APIs](runtime-camera.md):

```cpp
arc::scene::camera_ray ray;
const arc::math::vector2f logical{
    static_cast<float>(command.x) / camera.viewport.dpi_scale,
    static_cast<float>(command.y) / camera.viewport.dpi_scale};
if (arc::scene::screen_to_ray(camera, logical, ray)) {
    const auto hit = arc::scene::raycast_scene(
        world, nullptr, ray.origin, ray.direction, 1000.0f);
    // Project policy decides whether to select hit.entity or intersect ground.
}
```

Use a current camera snapshot and world transforms. The example uses conservative
entity bounds without a renderer; `hit.exact` distinguishes exact geometry hits.
UI hit testing, selection filters, maximum range and ground-plane policy belong
to the project. INPUT-1 acceptance uses the cooked external fixture's imported
object, an offset viewport at DPI 2, and a project-owned ground plane. Visible
selection feedback and runtime widgets remain GFX-3/UI-1/UI-2 work.
