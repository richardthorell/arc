#pragma once

#include <arc/physics/physics.h>
#include <arc/physics/world.h>

#include <memory>
#include <string_view>

namespace arc::physics
{

struct backend_config
{
    std::uint32_t max_bodies = 65536;
    std::uint32_t max_body_pairs = 65536;
    std::uint32_t max_contact_constraints = 10240;
};

class backend
{
public:
    virtual ~backend() = default;

    backend(const backend&) = delete;
    backend& operator=(const backend&) = delete;
    backend(backend&&) = delete;
    backend& operator=(backend&&) = delete;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual bool initialized() const noexcept = 0;
    [[nodiscard]] virtual world_result<world_ptr> create_world(const world_config&)
    {
        return world_result<world_ptr>::failure("This backend does not implement physics worlds");
    }

protected:
    backend() = default;
};

using backend_ptr = std::unique_ptr<backend>;
using backend_factory = backend_ptr (*)(const backend_config& config);

/** Returns null for invalid limits or an incompatible existing Jolt owner. */
[[nodiscard]] backend_ptr create_jolt_backend(const backend_config& config = {});

} // namespace arc::physics
