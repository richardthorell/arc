#include "windows_offline_qa_input.h"

#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace
{
using arc::platform::windows::offline_qa_input_gate;

struct delivered_message
{
    UINT message{};
    WPARAM wparam{};
    LPARAM lparam{};
};

struct window_state
{
    explicit window_state(bool isolated) : gate(isolated) {}
    offline_qa_input_gate gate;
    std::array<delivered_message, 64> delivered{};
    std::size_t count{};
    bool overflow{}, reenter{}, nested_delivered{};

    void clear()
    {
        count = 0;
        overflow = false;
    }
};

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam)
{
    if (message == WM_NCCREATE)
    {
        auto* state = static_cast<window_state*>(reinterpret_cast<const CREATESTRUCTW*>(lparam)->lpCreateParams);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(state));
        if (!state->gate.attach(window)) return FALSE;
    }
    auto* state = reinterpret_cast<window_state*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (state && !state->gate.route(message, wparam, lparam)) return 0;
    if (state && message == WM_NCDESTROY)
    {
        state->gate.detach(window);
        SetWindowLongPtrW(window, GWLP_USERDATA, 0);
    }
    if (state &&
        (message == WM_SETFOCUS || message == WM_KILLFOCUS || message == WM_KEYDOWN || message == WM_KEYUP ||
         message == WM_MOUSEMOVE || message == WM_LBUTTONDOWN || message == WM_LBUTTONUP || message == WM_MOUSEWHEEL ||
         message == WM_INPUT || message == WM_INPUT_DEVICE_CHANGE || message == WM_CAPTURECHANGED ||
         message == WM_CANCELMODE || message == WM_SIZE || message == WM_CLOSE))
    {
        if (state->count < state->delivered.size())
            state->delivered[state->count++] = {message, wparam, lparam};
        else
            state->overflow = true;
        if (state->reenter && message == WM_KEYDOWN)
        {
            // An ordinary desktop message nested inside a scripted handler
            // must not inherit authority from the outer envelope.
            state->reenter = false;
            SendMessageW(window, WM_KILLFOCUS, 0, 0);
            SendMessageW(window, WM_KEYDOWN, 'X', 0);
            state->nested_delivered = offline_qa_input_gate::send(window, WM_MOUSEMOVE, 0, MAKELPARAM(9, 11));
        }
        return 0;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

class test_windows
{
public:
    test_windows()
    {
        WNDCLASSW definition{};
        definition.lpfnWndProc = window_proc;
        definition.hInstance = GetModuleHandleW(nullptr);
        definition.lpszClassName = class_name;
        if (!RegisterClassW(&definition)) throw std::runtime_error("Cannot register QA input test window");
    }
    ~test_windows()
    {
        for (auto window : windows_)
            if (window) DestroyWindow(window);
        UnregisterClassW(class_name, GetModuleHandleW(nullptr));
    }
    HWND create(window_state& state)
    {
        for (auto& window : windows_)
            if (!window)
            {
                window = CreateWindowExW(0, class_name, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr,
                                         GetModuleHandleW(nullptr), &state);
                if (!window) throw std::runtime_error("Cannot create QA input test window");
                state.clear();
                return window;
            }
        throw std::runtime_error("Too many QA input test windows");
    }

private:
    static constexpr wchar_t class_name[] = L"ARC.OfflineQA.InputGate.Test";
    std::array<HWND, 2> windows_{};
};

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void run()
{
    // States outlive the windows and their final WM_NCDESTROY callbacks.
    window_state qa(true), ordinary(false);
    test_windows windows;
    const HWND qa_window = windows.create(qa);
    const HWND ordinary_window = windows.create(ordinary);
    constexpr std::array<UINT, 12> desktop_messages{
        WM_KILLFOCUS,      WM_SETFOCUS,  WM_KEYDOWN,    WM_KEYUP, WM_MOUSEMOVE,
        WM_LBUTTONDOWN,    WM_LBUTTONUP, WM_MOUSEWHEEL, WM_INPUT, WM_INPUT_DEVICE_CHANGE,
        WM_CAPTURECHANGED, WM_CANCELMODE};
    for (const UINT message : desktop_messages)
    {
        SendMessageW(qa_window, message, 'P', MAKELPARAM(31, 47));
        SendMessageW(ordinary_window, message, 'P', MAKELPARAM(31, 47));
    }
    require(qa.count == 0, "QA delivered untagged desktop input");
    require(ordinary.count == desktop_messages.size(), "Ordinary window lost normal input");
    require(!offline_qa_input_gate::send(ordinary_window, WM_KEYDOWN, 'P'), "QA envelope reached an ordinary window");
    require(!offline_qa_input_gate::send(qa_window, WM_INPUT, 0, 1), "QA accepted a fabricated raw-input handle");
    // A posted message is untagged too, even though DispatchMessage runs on
    // the same thread as the script. It cannot be mistaken for an envelope.
    require(PostMessageW(qa_window, WM_KILLFOCUS, 0, 0) != FALSE, "Cannot post desktop focus input");
    MSG pending{};
    while (PeekMessageW(&pending, qa_window, 0, 0, PM_REMOVE))
        DispatchMessageW(&pending);
    require(qa.count == 0, "QA delivered posted desktop focus input");

    constexpr std::array<UINT, 9> script{WM_KILLFOCUS,   WM_SETFOCUS,       WM_KEYDOWN,    WM_KEYUP,    WM_MOUSEMOVE,
                                         WM_LBUTTONDOWN, WM_CAPTURECHANGED, WM_CANCELMODE, WM_LBUTTONUP};
    for (const UINT message : script)
        require(offline_qa_input_gate::send(qa_window, message, 'P', MAKELPARAM(31, 47)),
                "QA did not deliver a scripted message");
    require(qa.count == script.size(), "Scripted input delivered an unexpected message count");
    for (std::size_t index = 0; index < script.size(); ++index)
        require(qa.delivered[index].message == script[index] && qa.delivered[index].wparam == 'P' &&
                    qa.delivered[index].lparam == MAKELPARAM(31, 47),
                "Scripted message lost its original Win32 parameters/order");

    qa.clear();
    qa.reenter = true;
    require(offline_qa_input_gate::send(qa_window, WM_KEYDOWN, 'P'), "Outer QA envelope was not delivered");
    require(qa.nested_delivered && qa.count == 2 && qa.delivered[0].message == WM_KEYDOWN &&
                qa.delivered[1].message == WM_MOUSEMOVE,
            "Reentrant desktop input inherited script authority or nested script was lost");
    bool cross_thread_delivered = true;
    std::thread other([&] { cross_thread_delivered = offline_qa_input_gate::send(qa_window, WM_KEYDOWN, 'P'); });
    other.join();
    require(!cross_thread_delivered && qa.count == 2, "QA allowed a cross-thread envelope");

    qa.clear();
    SendMessageW(qa_window, WM_SIZE, 0, MAKELPARAM(960, 540));
    SendMessageW(qa_window, WM_CLOSE, 0, 0);
    require(qa.count == 2 && qa.delivered[0].message == WM_SIZE && qa.delivered[1].message == WM_CLOSE,
            "QA isolation swallowed window resize or close");
    require(!qa.overflow && !ordinary.overflow, "Input test recorder overflowed");
}
} // namespace

int main()
{
    try
    {
        run();
        std::cout << "Offline QA Win32 input isolation passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
