// SPDX-License-Identifier: MIT
#include "cases.hpp"

#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (!n) n = 1;
    void* p;
    if (alignment) {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::numeric_limits<std::size_t>::max() - alignment) throw std::bad_alloc{};
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    } else {
        p = std::malloc(n);
    }
    if (!p) throw std::bad_alloc{};
    return p;
}

void free_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace cases;
    for (int m = 1; m <= 8; ++m) {
        for (auto mode : {Mode::sample, Mode::greedy}) {
            for (auto format : {Format::logits, Format::probabilities}) {
                Data d(11, m, 67);
                fill_parity(d, mode, format);
                auto b = d.batch(mode, format);
                b.slots = d.slots.data();
                const auto before = allocations;
                for (int k = 0; k < 50; ++k) {
                    b.sequence_base += b.batch_size;
                    CHECK(verify(b));
                }
                CHECK(allocations == before);
                CHECK(d.results[m].accepted_count == m);
            }
        }
    }
}
