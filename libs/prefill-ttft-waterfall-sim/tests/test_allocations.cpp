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

#include <cstddef>
#include <new>

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    bytes = std::max(bytes, std::size_t{1});
    void* result = nullptr;
    if (alignment == 0) {
        result = std::malloc(bytes);
    } else {
#ifdef _WIN32
        result = _aligned_malloc(bytes, alignment);
#else
        const auto rounded = (bytes + alignment - 1) / alignment * alignment;
        if (rounded >= bytes) {
            result = std::aligned_alloc(alignment, rounded);
        }
#endif
    }
    if (!result) {
        throw std::bad_alloc{};
    }
    return result;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    auto config = test::unit_config();
    config.model = {2, 7, 2, 1, 1, 16, 1, 2};
    config.chunk_tokens = 8;
    const ttft::Simulator simulator(config);
    std::array<ttft::ExpertId, 2 * 58 * 2> trace{};
    for (std::size_t i = 0; i < trace.size(); ++i) {
        trace[i] = static_cast<ttft::ExpertId>(i % config.model.experts);
    }
    std::array<ttft::Step, 16> steps;
    double sum = 0;
    const auto before = allocations;
    for (auto arch : test::architectures) {
        sum += simulator.simulate({ttft::max_prompt}, arch).ttft_ms;
        sum += simulator.simulate({58, 2, 1}, arch, steps).ttft_ms;
        sum += simulator.replay({58, 2, 1}, arch, trace, steps).ttft_ms;
    }
    test::check(allocations == before);
    test::check(sum > 0 && steps[0].done_ms > 0);
}
