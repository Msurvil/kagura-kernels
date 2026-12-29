#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "test_support.hpp"

#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace allocation_probe {

std::size_t calls = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++calls;
    if (bytes == 0) {
        bytes = 1;
    }
    void* block = nullptr;
    if (alignment == 0) {
        block = std::malloc(bytes);
    } else {
#ifdef _WIN32
        block = _aligned_malloc(bytes, alignment);
#else
        const auto mask = alignment - 1;
        if (bytes <= std::numeric_limits<std::size_t>::max() - mask) {
            block = std::aligned_alloc(alignment, (bytes + mask) & ~mask);
        }
#endif
    }
    if (!block) {
        throw std::bad_alloc{};
    }
    return block;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace allocation_probe

void* operator new(std::size_t n) { return allocation_probe::allocate(n); }
void* operator new[](std::size_t n) { return allocation_probe::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocation_probe::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocation_probe::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { allocation_probe::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { allocation_probe::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    allocation_probe::release_aligned(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    allocation_probe::release_aligned(p);
}

int main() {
    std::vector<ps::RequestState> requests;
    for (ps::Tokens i = 0; i < 256; ++i) {
        const auto prompt = i % 8 == 0 ? 0u : 10u + i * 17u;
        requests.emplace_back(ps::Request{ps::Time{i}, prompt, 32, 50ms, 8ms});
    }
    CHECK(allocation_probe::calls > 0);
    for (auto policy : {ps::Policy::PrefillFirst, ps::Policy::DecodeFirstFixedChunk,
                        ps::Policy::AdaptiveDualSlo}) {
        ps::DualSloScheduler scheduler(requests.size(), {}, policy);
        const auto before = allocation_probe::calls;
        for (int i = 0; i < 512; ++i) {
            const auto plan = scheduler.plan_next_step(i * 200us, requests);
            CHECK(!plan.allocations.empty());
            CHECK(plan.decode_tokens + plan.prefill_tokens <= 512);
        }
        CHECK(allocation_probe::calls == before);
    }
}
