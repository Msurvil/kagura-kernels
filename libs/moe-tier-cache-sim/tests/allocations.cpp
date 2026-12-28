// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"
#include "test.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace {
// Single-threaded test process. Count both ordinary and over-aligned C++
// allocations. Use the same portable aligned storage on Windows and Linux.
std::size_t calls = 0;

void* allocate(std::size_t size, std::size_t alignment) {
    ++calls;
    if (size == 0) size = 1;
    const auto overhead = sizeof(void*) + alignment - 1;
    if (size > std::numeric_limits<std::size_t>::max() - overhead) throw std::bad_alloc();
    void* raw = std::malloc(size + overhead);
    if (!raw) throw std::bad_alloc();
    void* result = static_cast<char*>(raw) + sizeof(void*);
    auto space = size + alignment - 1;
    (void)std::align(alignment, size, result, space);
    std::memcpy(static_cast<char*>(result) - sizeof(void*), &raw, sizeof(void*));
    return result;
}

void deallocate(void* p) noexcept {
    if (!p) return;
    void* raw = nullptr;
    std::memcpy(&raw, static_cast<char*>(p) - sizeof(void*), sizeof(void*));
    std::free(raw);
}
} // namespace

void* operator new(std::size_t n) { return allocate(n, alignof(std::max_align_t)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { deallocate(p); }
void operator delete[](void* p) noexcept { deallocate(p); }
void operator delete(void* p, std::size_t) noexcept { deallocate(p); }
void operator delete[](void* p, std::size_t) noexcept { deallocate(p); }
void operator delete(void* p, std::align_val_t) noexcept { deallocate(p); }
void operator delete[](void* p, std::align_val_t) noexcept { deallocate(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { deallocate(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { deallocate(p); }

int main() {
    using namespace moe_cache;
    const auto trace = generate(Workload::shift, {2, 128, 8, 5}, 1024, 42);
    const auto freq = histogram(trace, 128);
    Markov predictor(trace, 128);
    std::array<Expert, 4> predictions{};
    for (const auto policy : policies) {
        const auto initial = calls;
        LayerCache cache(128, {31, 64}, policy, freq[1]);
        CHECK(calls > initial);
        const auto before = calls;
        for (std::size_t r = 0; r < trace.rounds(); ++r) {
            predictor.predict(0, trace.at(r, 0), cache, predictions);
            cache.access(trace.at(r, 1));
            CHECK(cache.valid());
        }
        CHECK(calls == before);
    }
    std::cout << "5120 predictions and batches, 0 hot-path allocations\n";
}
