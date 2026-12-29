#pragma once

#include <windows.h>

#include <utility>

namespace arc::platform::windows
{
/** Private, opt-in input isolation for a scripted QA window. */
class offline_qa_input_gate
{
public:
    explicit offline_qa_input_gate(bool enabled = false) noexcept : enabled_(enabled) {}
    offline_qa_input_gate(const offline_qa_input_gate&) = delete;
    offline_qa_input_gate& operator=(const offline_qa_input_gate&) = delete;

    [[nodiscard]] bool enabled() const noexcept
    {
        return enabled_;
    }

    bool attach(HWND window) noexcept
    {
        return !enabled_ || SetPropW(window, property_name, this) != FALSE;
    }

    void detach(HWND window) noexcept
    {
        if (enabled_ && GetPropW(window, property_name) == this) RemovePropW(window, property_name);
    }

    /** Run before input backends and framework dispatch. Never decode an
     * arbitrary message pointer: only the outstanding same-thread envelope
     * registered by send() belongs to this window. Consuming it once also
     * prevents reentrant desktop messages from inheriting script authority. */
    bool route(UINT& message, WPARAM& wparam, LPARAM& lparam) noexcept
    {
        if (!enabled_) return true;
        if (message != envelope_message) return !desktop_input(message);
        if (!pending_ || wparam != reinterpret_cast<WPARAM>(this) || lparam != reinterpret_cast<LPARAM>(pending_))
            return false;
        auto* value = std::exchange(pending_, nullptr);
        value->delivered = true;
        message = value->message;
        wparam = value->wparam;
        lparam = value->lparam;
        return true;
    }

    [[nodiscard]] static bool send(HWND window, UINT message, WPARAM wparam = 0, LPARAM lparam = 0) noexcept
    {
        if (GetWindowThreadProcessId(window, nullptr) != GetCurrentThreadId() || !script_input(message)) return false;
        auto* gate = static_cast<offline_qa_input_gate*>(GetPropW(window, property_name));
        if (!gate || !gate->enabled_) return false;
        envelope value{message, wparam, lparam};
        auto* previous = std::exchange(gate->pending_, &value);
        SendMessageW(window, envelope_message, reinterpret_cast<WPARAM>(gate), reinterpret_cast<LPARAM>(&value));
        gate->pending_ = previous;
        return value.delivered;
    }

private:
    static bool script_input(UINT message) noexcept
    {
        return message == WM_SETFOCUS || message == WM_KILLFOCUS || message == WM_CANCELMODE ||
               message == WM_CAPTURECHANGED || (message >= WM_KEYFIRST && message <= WM_KEYLAST) ||
               (message >= WM_MOUSEFIRST && message <= WM_MOUSELAST);
    }

    static bool desktop_input(UINT message) noexcept
    {
        return script_input(message) || message == WM_INPUT || message == WM_INPUT_DEVICE_CHANGE ||
               message == WM_ACTIVATE || message == WM_ACTIVATEAPP || message == WM_MOUSEACTIVATE ||
               message == WM_MOUSEHOVER || message == WM_MOUSELEAVE ||
               (message >= WM_NCMOUSEMOVE && message <= WM_NCXBUTTONDBLCLK) ||
               (message >= WM_POINTERUPDATE && message <= WM_POINTERLEAVE) || message == WM_POINTERCAPTURECHANGED ||
               message == WM_POINTERWHEEL || message == WM_POINTERHWHEEL;
    }

    struct envelope
    {
        UINT message{};
        WPARAM wparam{};
        LPARAM lparam{};
        bool delivered{};
    };
    static constexpr UINT envelope_message = WM_APP + 0x415;
    static constexpr wchar_t property_name[] = L"ARC.OfflineQA.InputGate";
    bool enabled_{};
    envelope* pending_{};
};
} // namespace arc::platform::windows
