#include "check.hpp"
#include "draft_overlap/model.hpp"

#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* memory = std::malloc(bytes ? bytes : 1)) {
        return memory;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { ::operator delete(memory); }
void operator delete(void* memory, std::size_t) noexcept { ::operator delete(memory); }
void operator delete[](void* memory, std::size_t) noexcept { ::operator delete(memory); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    bytes = bytes ? bytes : 1;
#if defined(_MSC_VER)
    void* memory = _aligned_malloc(bytes, a);
#else
    const auto rounded = (bytes + a - 1) / a * a;
    void* memory = rounded < bytes ? nullptr : std::aligned_alloc(a, rounded);
#endif
    if (memory) {
        return memory;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* memory, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(memory);
#else
    std::free(memory);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    const auto before = allocations;
    double checksum = 0.0;
    for (std::size_t k : {2u, 8u, 64u}) {
        const draft_overlap::LayerModel model(k);
        for (unsigned step = 0; step <= 100; ++step) {
            const double h = static_cast<double>(step) / 100.0;
            checksum += model.binomial(h).speedup();
            const auto trace = draft_overlap::MissDistribution::simulate(k, h, 100, step);
            checksum += model.evaluate(trace).overlap_us;
        }
        checksum += model.frontier().tolerance_hit_rate;
    }
    test::require(allocations == before);
    test::require(checksum > 0.0);
}
