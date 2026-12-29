#include "test_support.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

constinit std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    bytes = bytes == 0 ? 1 : bytes;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _WIN32
        ptr = ::_aligned_malloc(bytes, alignment);
#else
        if (::posix_memalign(&ptr, alignment, bytes) != 0) {
            ptr = nullptr;
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    using pin_mon::GiB;
    pin_mon::PinBudgetController controller;
    pin_mon::HostRamSampler host;
    constexpr std::array trace{test::ram(80 * GiB), test::ram(20 * GiB), test::ram(8 * GiB)};
    const auto before = test::allocations.load();
    for (int pass = 0; pass < 20000; ++pass) {
        pin_mon::MockRamSampler mock(trace);
        test::check(controller.poll(mock).tier == pin_mon::Tier::PinnedLocked);
        test::check(controller.try_reserve_pin(4096));
        test::check(controller.release_pin(2048));
        test::check(!controller.try_reserve_pin(64 * GiB));
        test::check(controller.poll(mock).bytes_to_downgrade() == 2048);
        test::check(controller.release_pin(2048));
        test::check(controller.poll(mock).tier == pin_mon::Tier::ColdStorage);
        test::check(!controller.poll(mock).telemetry);
        test::check(controller.snapshot().current_pinned == 0);
    }
    for (int pass = 0; pass < 32; ++pass) {
        test::check(controller.poll(host).telemetry.has_value());
    }
    test::check(test::allocations.load() == before);
}
