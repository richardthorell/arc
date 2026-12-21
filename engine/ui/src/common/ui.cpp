#include <arc/ui/ui.h>

#include <algorithm>
#include <cmath>

namespace arc::ui
{
namespace
{
bool valid(render::ui_rect r) noexcept
{
    return std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.width) && std::isfinite(r.height) &&
           r.width >= 0 && r.height >= 0 && std::isfinite(r.x + r.width) && std::isfinite(r.y + r.height);
}
} // namespace

render::ui_rect layout(render::ui_rect parent, anchors value, float scale) noexcept
{
    if (!valid(parent) || !std::isfinite(scale) || scale <= 0) return {};
    const render::ui_rect result{parent.x + parent.width * value.minimum[0] + value.offsets.x * scale,
                                 parent.y + parent.height * value.minimum[1] + value.offsets.y * scale,
                                 parent.width * (value.maximum[0] - value.minimum[0]) + value.offsets.width * scale,
                                 parent.height * (value.maximum[1] - value.minimum[1]) + value.offsets.height * scale};
    return valid(result) ? result : render::ui_rect{};
}

render::ui_rect intersect(render::ui_rect a, render::ui_rect b) noexcept
{
    if (!valid(a) || !valid(b)) return {};
    const auto x = std::max(a.x, b.x), y = std::max(a.y, b.y);
    return {x, y, std::max(0.0f, std::min(a.x + a.width, b.x + b.width) - x),
            std::max(0.0f, std::min(a.y + a.height, b.y + b.height) - y)};
}

bool contains(render::ui_rect r, math::vector2f p) noexcept
{
    return valid(r) && p[0] >= r.x && p[1] >= r.y && p[0] < r.x + r.width && p[1] < r.y + r.height;
}

const widget* context::find(widget_id id) const noexcept
{
    const auto it = std::find_if(widgets_.begin(), widgets_.end(), [id](const widget& w) { return w.id == id; });
    return it == widgets_.end() ? nullptr : &*it;
}
const widget* context::hit(math::vector2f point) const noexcept
{
    const auto it = std::find_if(widgets_.rbegin(), widgets_.rend(),
                                 [point](const widget& w) { return contains(w.bounds, point); });
    return it == widgets_.rend() ? nullptr : &*it;
}
bool context::actionable(widget_id id) const noexcept
{
    const auto* w = find(id);
    return w && w->enabled && w->focusable && w->bounds.width > 0 && w->bounds.height > 0;
}
bool context::set_widgets(std::span<const widget> widgets, bool modal)
{
    if (widgets.size() > 1024) return false;
    for (std::size_t i = 0; i < widgets.size(); ++i)
    {
        if (!widgets[i].id.valid() || !valid(widgets[i].bounds)) return false;
        for (std::size_t j = 0; j < i; ++j)
            if (widgets[i].id == widgets[j].id) return false;
    }
    widgets_.assign(widgets.begin(), widgets.end());
    modal_ = modal;
    if (!actionable(focused_)) focused_ = {};
    if (!actionable(captured_)) captured_ = {};
    if (!actionable(keyboard_)) keyboard_ = {};
    hovered_ = {};
    return true;
}
bool context::focus(widget_id id) noexcept
{
    if (id.valid() && !actionable(id)) return false;
    if (focused_ != id) keyboard_ = {};
    focused_ = id;
    return true;
}
void context::cancel() noexcept
{
    focused_ = hovered_ = captured_ = keyboard_ = {};
    pointer_down_ = pointer_owned_ = keyboard_down_ = keyboard_owned_ = false;
}
event_result context::process(input_event event) noexcept
{
    const auto* under = hit(event.position);
    switch (event.kind)
    {
        case input_kind::cancel:
            cancel();
            return {};
        case input_kind::pointer_move:
            hovered_ = under && under->enabled ? under->id : widget_id{};
            return {modal_ || pointer_owned_ || under != nullptr};
        case input_kind::pointer_press:
            if (event.repeat || pointer_down_) return {pointer_owned_ || modal_};
            pointer_down_ = true;
            pointer_owned_ = modal_ || under != nullptr;
            captured_ = under && actionable(under->id) ? under->id : widget_id{};
            (void)focus(captured_);
            return {pointer_owned_};
        case input_kind::pointer_release:
        {
            const bool owned = pointer_owned_;
            const auto activated =
                pointer_down_ && captured_.valid() && under && under->id == captured_ && actionable(captured_)
                    ? captured_
                    : widget_id{};
            pointer_down_ = pointer_owned_ = false;
            captured_ = {};
            return {owned || modal_, activated};
        }
        case input_kind::focus_next:
        case input_kind::focus_previous:
        {
            if (event.repeat) return {modal_ || focused_.valid()};
            const auto* current = find(focused_);
            const auto count = static_cast<int>(widgets_.size());
            const bool forward = event.kind == input_kind::focus_next;
            const auto start = current ? static_cast<int>(current - widgets_.data()) : (forward ? -1 : 0);
            for (int step = 1; step <= count; ++step)
            {
                const auto index = (start + (forward ? step : -step) + count) % count;
                if (actionable(widgets_[index].id))
                {
                    (void)focus(widgets_[index].id);
                    return {true};
                }
            }
            return {modal_};
        }
        case input_kind::activate_press:
            if (keyboard_down_ || event.repeat) return {keyboard_owned_ || modal_};
            keyboard_down_ = true;
            keyboard_ = actionable(focused_) ? focused_ : widget_id{};
            keyboard_owned_ = keyboard_.valid() || modal_;
            return {keyboard_owned_};
        case input_kind::activate_release:
        {
            const auto activated =
                keyboard_down_ && keyboard_ == focused_ && actionable(keyboard_) ? keyboard_ : widget_id{};
            const bool owned = keyboard_owned_;
            keyboard_down_ = keyboard_owned_ = false;
            keyboard_ = {};
            return {owned || modal_, activated};
        }
    }
    return {};
}
} // namespace arc::ui
