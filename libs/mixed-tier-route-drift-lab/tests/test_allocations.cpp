#include "check.hpp"
#include "route_drift/synthetic.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations{};

void* counted(void* ptr) {
    if (!ptr) {
        throw std::bad_alloc();
    }
    ++allocations;
    return ptr;
}
} // namespace

void* operator new(std::size_t bytes) {
    return counted(std::malloc(bytes == 0 ? 1 : bytes));
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }

void* operator new(std::size_t bytes, std::align_val_t requested) {
    const auto alignment = static_cast<std::size_t>(requested);
    if (bytes == 0) {
        bytes = 1;
    }
#ifdef _WIN32
    return counted(_aligned_malloc(bytes, alignment));
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::bad_alloc();
    }
    const auto size = (bytes + alignment - 1) / alignment * alignment;
    return counted(std::aligned_alloc(alignment, size));
#endif
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
    return ::operator new(bytes, alignment);
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
void operator delete[](void* ptr, std::align_val_t alignment) noexcept {
    ::operator delete(ptr, alignment);
}
void operator delete(void* ptr, std::size_t, std::align_val_t alignment) noexcept {
    ::operator delete(ptr, alignment);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t alignment) noexcept {
    ::operator delete(ptr, alignment);
}

using namespace route_drift;
using namespace test;

int main() {
    constexpr std::size_t rows = 31;
    constexpr std::size_t experts = 129;
    std::array<float, rows * experts> a{}, b{};
    generate_layer(5, 7, experts, {.noise_sigma = 0.1f}, a, b);
    std::array<Route, rows> base, changed;
    std::array<double, rows> margins{}, overlaps{};
    std::array<Metrics, rows> metrics{};
    for (const auto backend : {Backend::scalar, Backend::automatic}) {
        const auto before = allocations;
        DriftTracker tracker(rows, {.backend = backend});
        check(allocations > before);
        const auto start = allocations;
        for (const auto k : {6u, 32u}) {
            tracker.reset();
            for (std::size_t layer = 0; layer < layer_count; ++layer) {
                select_routes(a, experts, k, base, backend);
                select_routes(b, experts, k, changed, backend);
                batch_margins(a, experts, k, margins, backend);
                batch_jaccard(base, changed, overlaps, backend);
                tracker.push_layer(base, changed, metrics);
                for (std::size_t i = 0; i < rows; ++i) {
                    check(margins[i] == base[i].margin());
                    check(overlaps[i] == metrics[i].jaccard);
                    check(compare(base[i], changed[i], 0.9, backend) == metrics[i]);
                }
            }
        }
        check(start == allocations);
    }
}
