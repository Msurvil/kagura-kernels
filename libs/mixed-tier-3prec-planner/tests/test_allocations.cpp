#include "moe/trace.hpp"
#include "support.hpp"

#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::size_t alignment) {
    ++allocations;
#ifdef _MSC_VER
    auto p = _aligned_malloc(bytes ? bytes : 1, alignment);
#else
    const auto blocks = bytes ? 1 + (bytes - 1) / alignment : 1;
    auto p = std::aligned_alloc(alignment, blocks * alignment);
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void aligned_release(void* p) {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, std::size_t(a)); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    const auto p = fixture();
    const auto plan = solve_exact(p);
    const TraceSampler sampler(p, plan);
    const auto before = allocations;
    CHECK(before > 0);
    double sum = 0;
    for (unsigned i = 0; i < 100; ++i) {
        sum += evaluate(p, plan).objective(0.5);
        sum += sampler.sample(1000, i).distortion;
    }
    CHECK(allocations == before);
    CHECK(sum > 0);
}
