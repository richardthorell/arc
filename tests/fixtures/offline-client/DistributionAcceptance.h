#pragma once

#include <arc/framework/runtime.h>
#include <arc/project/input_rebinding.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace offline_fixture
{
// Opt-in packaged QA uses the host's documented LOCALAPPDATA/ARC/<projectGuid>
// location. The harness supplies that path because activate_scene does not
// expose the packaged session's writable_storage_root to project callbacks.
inline void verify_distribution_settings(arc::framework::runtime& host)
{
#if defined(_MSC_VER)
    std::size_t phase_size{};
    if (::getenv_s(&phase_size, nullptr, 0, "ARC_QA_DISTRIBUTION_PHASE") != 0)
        throw std::runtime_error("Cannot read distribution settings QA phase");
    if (phase_size == 0) return;
    std::string requested(phase_size, '\0');
    if (::getenv_s(&phase_size, requested.data(), requested.size(), "ARC_QA_DISTRIBUTION_PHASE") != 0 ||
        phase_size == 0)
        throw std::runtime_error("Cannot read distribution settings QA phase");
    requested.resize(phase_size - 1);
#else
    const auto* requested = std::getenv("ARC_QA_DISTRIBUTION_PHASE");
    if (!requested) return;
#endif
    const std::string_view phase{requested};
    if (phase != "save" && phase != "load") throw std::runtime_error("Invalid distribution settings QA phase");
#if defined(_MSC_VER)
    std::size_t root_size{};
    if (::_wgetenv_s(&root_size, nullptr, 0, L"ARC_QA_USER_SETTINGS_ROOT") != 0 || root_size == 0)
        throw std::runtime_error("Distribution settings QA has no user storage root");
    std::wstring supplied_root(root_size, L'\0');
    if (::_wgetenv_s(&root_size, supplied_root.data(), supplied_root.size(), L"ARC_QA_USER_SETTINGS_ROOT") != 0 ||
        root_size == 0)
        throw std::runtime_error("Cannot read distribution settings QA user storage root");
    supplied_root.resize(root_size - 1);
#else
#if defined(_WIN32)
    const auto* supplied_root = _wgetenv(L"ARC_QA_USER_SETTINGS_ROOT");
#else
    const auto* supplied_root = std::getenv("ARC_QA_USER_SETTINGS_ROOT");
#endif
    if (!supplied_root) throw std::runtime_error("Distribution settings QA has no user storage root");
#endif
    const std::filesystem::path root{supplied_root};
    if (!root.is_absolute()) throw std::runtime_error("Distribution settings root is not absolute");

    using namespace arc;
    const auto key = [](input::key value)
    {
        return input::input_binding{.device = input::input_device_type::keyboard,
                                    .control = input::make_key_control(value)};
    };
    project::input_config defaults;
    defaults.contexts.push_back(
        {.name = "DistributionQA", .actions = {{.name = "DistributionAccept", .bindings = {key(input::key::space)}}}});
    project::input_rebinding_profile profile(std::move(defaults));
    const project::input_mapping_target target{
        .context = "DistributionQA", .name = "DistributionAccept", .kind = project::input_mapping_kind::action};
    const auto path = project::input_user_overrides_path(root, 0);
    if (phase == "save")
    {
        if (std::filesystem::exists(path)) throw std::runtime_error("Distribution QA first launch has stale settings");
        if (!profile.replace_bindings(target, {{.binding = key(input::key::enter)}}))
            throw std::runtime_error("Cannot rebind distribution QA action");
        const auto saved = project::save_input_user_overrides(profile, path);
        if (!saved.succeeded) throw std::runtime_error(saved.error);
    }
    else
    {
        // Missing files normally mean empty overrides. Here they must fail:
        // otherwise a default-only relaunch could masquerade as persistence.
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("Saved distribution settings are missing");
        const auto loaded = project::load_input_user_overrides(profile, path);
        if (!loaded.succeeded) throw std::runtime_error(loaded.error);
    }
    const auto effective = profile.effective_mapping(target);
    const auto original = profile.default_mapping(target);
    if (!effective || effective->bindings.size() != 1 || !original || original->bindings.size() != 1 ||
        effective->bindings.front().binding.control != input::make_key_control(input::key::enter) ||
        original->bindings.front().binding.control != input::make_key_control(input::key::space))
        throw std::runtime_error("Distribution settings did not preserve a user override over immutable defaults");

    auto& input = host.input();
    const auto installed = profile.install(input);
    if (!installed.succeeded) throw std::runtime_error(installed.error);
    const auto keyboard = input.connect_device(
        {.type = input::input_device_type::keyboard, .name = "Distribution QA", .capabilities = {.buttons = true}});
    input.begin_frame();
    const bool old_submitted = input.submit_button(keyboard, input::make_key_control(input::key::space), true);
    const bool old_inactive = !input.player(0).down("DistributionAccept");
    const bool new_submitted = input.submit_button(keyboard, input::make_key_control(input::key::enter), true);
    const bool new_active = input.player(0).down("DistributionAccept");
    (void)input.disconnect_device(keyboard);
    profile.reset_all();
    input.player(0).set_context_enabled("DistributionQA", false);
    if (!old_submitted || !old_inactive || !new_submitted || !new_active)
        throw std::runtime_error("Saved distribution binding did not drive the runtime semantic input action");
    std::cout << "ARC QA distribution settings " << (phase == "save" ? "saved" : "loaded")
              << " key=Enter default=Space semantic=verified\n";
}
} // namespace offline_fixture
