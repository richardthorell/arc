#pragma once

#include <arc/math/quaternion.h>
#include <cmath>

namespace Bistro
{
inline arc::math::quatf camera_rotation(float yaw, float pitch) noexcept
{
    const float sy = std::sin(yaw * 0.5f), cy = std::cos(yaw * 0.5f);
    const float sp = std::sin(pitch * 0.5f), cp = std::cos(pitch * 0.5f);
    // Hamilton composition: world Y yaw, then local X pitch. ARC quaternion
    // operator* is componentwise arithmetic, not rotation composition.
    return {cy * sp, sy * cp, -sy * sp, cy * cp};
}
} // namespace Bistro
