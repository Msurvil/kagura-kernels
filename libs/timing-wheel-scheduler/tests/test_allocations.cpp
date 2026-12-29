// SPDX-License-Identifier: MIT
#include <timing_wheel/timing_wheel.hpp>

#include <array>
#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* ptr = std::malloc(n == 0 ? 1 : n)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
    std::array<timing_wheel::TimerHandle, 4096> handles{};
    timing_wheel::TimingWheel wheel(handles.size());
    const auto baseline = allocations;
    std::size_t fired = 0;
    for (std::size_t i = 0; i < handles.size(); ++i) {
        handles[i] = wheel.schedule_after(1'048'576 + i * 257, i);
        if (!handles[i]) return EXIT_FAILURE;
    }
    for (std::size_t i = 0; i < handles.size(); i += 2) {
        if (!wheel.cancel(handles[i])) return EXIT_FAILURE;
    }
    if (wheel.next_expiry_tick() != 1'048'833 || !wheel.verify_invariants()) return EXIT_FAILURE;
    wheel.advance_to(wheel.max_delay, [&](auto, auto) { ++fired; });
    return fired == handles.size() / 2 && wheel.verify_invariants() && allocations == baseline
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
