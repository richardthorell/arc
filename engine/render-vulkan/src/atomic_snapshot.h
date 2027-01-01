#pragma once

#include <atomic>
#include <memory>
#include <utility>

namespace arc::render::vulkan::backend_detail
{
// Android NDK r30's libc++ lacks atomic<shared_ptr>. The older shared-pointer
// atomic operations preserve the same immutable snapshot publication contract.
template <typename T> class atomic_snapshot
{
public:
    using pointer = std::shared_ptr<const T>;

    atomic_snapshot() noexcept = default;
    atomic_snapshot(const atomic_snapshot&) = delete;
    atomic_snapshot& operator=(const atomic_snapshot&) = delete;

    [[nodiscard]] pointer load(std::memory_order order) const noexcept
    {
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
        return value_.load(order);
#else
        return std::atomic_load_explicit(&value_, order);
#endif
    }

    void store(pointer value, std::memory_order order) noexcept
    {
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
        value_.store(std::move(value), order);
#else
        std::atomic_store_explicit(&value_, std::move(value), order);
#endif
    }

    [[nodiscard]] pointer exchange(pointer value, std::memory_order order) noexcept
    {
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
        return value_.exchange(std::move(value), order);
#else
        return std::atomic_exchange_explicit(&value_, std::move(value), order);
#endif
    }

private:
#if defined(__cpp_lib_atomic_shared_ptr) && __cpp_lib_atomic_shared_ptr >= 201711L
    std::atomic<pointer> value_;
#else
    pointer value_;
#endif
};
} // namespace arc::render::vulkan::backend_detail
