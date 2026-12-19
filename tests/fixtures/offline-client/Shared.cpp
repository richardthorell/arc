#include "Shared.h"

namespace offline_fixture
{
unsigned data_version() noexcept
{
    return 1;
}
float fixed_step(float value) noexcept
{
    return value - 10.0F;
}
} // namespace offline_fixture
