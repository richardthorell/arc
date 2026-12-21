#pragma once

#include <arc/render/ui.h>

#include <span>

namespace arc::ui
{
struct widget_id
{
    std::uint64_t value{};
    [[nodiscard]] bool valid() const noexcept
    {
        return value != 0;
    }
    friend bool operator==(widget_id, widget_id) = default;
};

/** Anchors are fractions of the parent's physical rectangle. Offsets are logical
 * units scaled by dpi_scale. Equal anchors make a fixed-size panel; distinct
 * anchors stretch it. Returns an empty rectangle for invalid/negative extents. */
struct anchors
{
    math::vector2f minimum{}, maximum{};
    render::ui_rect offsets{};
};
[[nodiscard]] render::ui_rect layout(render::ui_rect parent, anchors value, float dpi_scale = 1) noexcept;
[[nodiscard]] render::ui_rect intersect(render::ui_rect a, render::ui_rect b) noexcept;
[[nodiscard]] bool contains(render::ui_rect bounds, math::vector2f point) noexcept;

/** One physical-pixel hit region, in painter order. Intersect bounds with the
 * visible clip before publishing. Disabled widgets still block pointer input;
 * panels use focusable=false. IDs must be unique and stable across layouts. */
struct widget
{
    widget_id id;
    render::ui_rect bounds;
    bool enabled{true};
    bool focusable{true};
};

/** Semantic input keeps platform key codes and binding policy out of the UI.
 * Map primary-pointer edges, Tab/Shift-Tab and Enter/Space in the project input
 * interceptor. Send cancel on focus loss. Positions use physical client pixels. */
enum class input_kind : std::uint8_t
{
    pointer_move,
    pointer_press,
    pointer_release,
    focus_next,
    focus_previous,
    activate_press,
    activate_release,
    cancel
};
struct input_event
{
    input_kind kind{};
    math::vector2f position{};
    bool repeat{};
};
struct [[nodiscard]] event_result
{
    bool consumed{};
    widget_id activated{};
};

/** Single-threaded interaction state, independent of simulation ticks. No event
 * queues or callbacks: apply activated IDs immediately and redraw from state.
 * Primary pointer and keyboard activations fire on release inside the same live
 * widget. Repeats, removal, disabling and focus loss cannot activate stale IDs. */
class context
{
public:
    /** Atomic layout replacement, <=1024 valid, unique IDs. Retains storage and
     * surviving focus/capture. Modal consumes input outside all regions too. */
    [[nodiscard]] bool set_widgets(std::span<const widget> widgets, bool modal = false);
    [[nodiscard]] event_result process(input_event event) noexcept;
    [[nodiscard]] bool focus(widget_id id) noexcept;
    void cancel() noexcept;
    [[nodiscard]] widget_id focused() const noexcept
    {
        return focused_;
    }
    [[nodiscard]] widget_id hovered() const noexcept
    {
        return hovered_;
    }
    [[nodiscard]] widget_id captured() const noexcept
    {
        return captured_;
    }

private:
    [[nodiscard]] const widget* find(widget_id id) const noexcept;
    [[nodiscard]] const widget* hit(math::vector2f point) const noexcept;
    [[nodiscard]] bool actionable(widget_id id) const noexcept;
    std::vector<widget> widgets_;
    widget_id focused_{}, hovered_{}, captured_{}, keyboard_{};
    bool modal_{}, pointer_down_{}, pointer_owned_{}, keyboard_down_{}, keyboard_owned_{};
};
} // namespace arc::ui
