#include "check.hpp"
#include "ddr5/tuner.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>
#include <numeric>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (n == 0) n = 1;
    void* p = nullptr;
    if (alignment == 0) p = std::malloc(n);
#ifdef _MSC_VER
    else p = _aligned_malloc(n, alignment);
#else
    else if (posix_memalign(&p, alignment, n)) p = nullptr;
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace ddr5;
    std::array<Word, 8195> data{};
    std::array<Word, 511> table{};
    std::iota(data.begin(), data.end(), Word{13});
    std::iota(table.begin(), table.end(), Word{2});
    const PrefetchSweepConfig config;
    const auto before = allocations.load();
    CHECK(before > 0);
    for (const auto& kernel : {Kernel::stream(data), Kernel::dot(data, data),
                               Kernel::columns(data, 9), Kernel::indirect(data, table)}) {
        const auto expected = kernel.reference();
        for (auto h : config.hints) {
            for (auto d : config.distances) {
                CHECK(kernel.run({h, d}) == expected);
                CHECK(kernel.run({h, d}, Backend::scalar) == expected);
            }
        }
    }
    CHECK(allocations.load() == before);
}
