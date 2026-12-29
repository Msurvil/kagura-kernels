// SPDX-License-Identifier: MIT
#include "../support/fixture.hpp"

#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void free_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
#ifdef _MSC_VER
    void* p = _aligned_malloc(n ? n : 1, a);
#else
    void* p = std::aligned_alloc(a, n ? ((n - 1) / a + 1) * a : a);
#endif
    if (!p) throw std::bad_alloc{};
    return p;
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    namespace rf = router_fused;
    fixture::Data data;
    data.randomize();
    rf::Mailbox mailbox{};
    const auto before = allocations;
    for (auto mode : {rf::ScoringMode::Softmax, rf::ScoringMode::SigmoidBias}) {
        for (int m = 1; m <= 8; ++m) {
            if (!rf::route_cpu(data.request(m, 384, 8, mode), mailbox)) return 1;
        }
    }
    return before > 0 && allocations == before && mailbox.acquire() == 16 ? 0 : 1;
}
