#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "check.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

namespace {

std::atomic<std::size_t> calls{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) noexcept {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (bytes == 0) {
        bytes = 1;
    }
    if (alignment == 0) {
        return std::malloc(bytes);
    }
#ifdef _WIN32
    return _aligned_malloc(bytes, alignment);
#else
    const auto pad = (alignment - bytes % alignment) % alignment;
    if (bytes > std::numeric_limits<std::size_t>::max() - pad) {
        return nullptr;
    }
    return std::aligned_alloc(alignment, bytes + pad);
#endif
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* checked(void* ptr) {
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

} // namespace

using Align = std::align_val_t;
using NoThrow = const std::nothrow_t&;

void* operator new(std::size_t n) { return checked(allocate(n)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, NoThrow) noexcept { return allocate(n); }
void* operator new[](std::size_t n, NoThrow) noexcept { return allocate(n); }
void* operator new(std::size_t n, Align a) { return checked(allocate(n, std::size_t(a))); }
void* operator new[](std::size_t n, Align a) { return ::operator new(n, a); }
void* operator new(std::size_t n, Align a, NoThrow) noexcept { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, Align a, NoThrow) noexcept { return allocate(n, std::size_t(a)); }

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, NoThrow) noexcept { std::free(ptr); }
void operator delete[](void* ptr, NoThrow) noexcept { std::free(ptr); }
void operator delete(void* ptr, Align) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, Align) noexcept { free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, Align) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, Align) noexcept { free_aligned(ptr); }
void operator delete(void* ptr, Align, NoThrow) noexcept { free_aligned(ptr); }
void operator delete[](void* ptr, Align, NoThrow) noexcept { free_aligned(ptr); }

int main() {
    using namespace vision_plan;
    using namespace example;
    const auto before_probe = calls.load();
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](64, Align{64}), Align{64});
    CHECK(calls.load() == before_probe + 2);

    const auto start = calls.load();
    auto result = DualWorkloadPlanner::create(config, text);
    CHECK(result.planner);
    auto& planner = *result.planner;
    for (std::uint32_t i = 0; i < 10000; ++i) {
        CHECK(planner.begin_vision({0, 3329}).status.code == Error::VisionOverBudget);
        CHECK(planner.begin_vision(image).status.ok());
        CHECK(planner.cancel_vision().ok());
        CHECK(planner.begin_vision({672, 200 + i % 665}).status.ok());
        CHECK(planner.activate_vision().ok());
        CHECK(planner.text_turn().status.code == Error::InvalidTransition);
        CHECK(planner.snapshot().total_mib() <= config.hard_ceiling_mib);
        CHECK(planner.finish_vision().ok());
        CHECK(planner.text_turn().status.ok());
        CHECK(planner.text_turn(text).status.ok());
        CHECK(planner.snapshot().resident == text);
    }
    CHECK(calls.load() == start);
}
