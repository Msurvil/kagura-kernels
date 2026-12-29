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
#include "qhess/diagonal.hpp"
#include "qhess/sensitivity.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

namespace {
std::atomic<std::size_t> allocations{};
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto boundary = static_cast<std::size_t>(alignment);
    size = size ? size : 1;
#ifdef _WIN32
    auto* p = _aligned_malloc(size, boundary);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (boundary - 1)) {
        throw std::bad_alloc();
    }
    auto* p = std::aligned_alloc(boundary, (size + boundary - 1) / boundary * boundary);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    qhess::InputDiagonal input(32);
    qhess::Hutchinson probe(8);
    std::array<double, 32> row{};
    std::array<double, 8> downstream{};
    std::array<double, 256> weights{}, diagonal{};
    std::array<qhess::ErrorCurve, 256> terms{};
    row.fill(0.75);
    weights.fill(0.5);
    weights[0] = -0.75;
    double sum = 0;
    const auto before = allocations.load();
    test::check(before > 0);
    for (unsigned i = 0; i < 64; ++i) {
        input.reset();
        input.observe(row, 0.5);
        input.observe(row);
        probe.estimate(downstream, 5, i, [](auto z, auto hz) {
            for (std::size_t j = 0; j < z.size(); ++j) {
                hz[j] = z[j] + 0.125 * z[(j + 1) % z.size()];
            }
        });
        input.expand(downstream, diagonal);
        qhess::regularize(diagonal);
        const auto score = qhess::estimate_sensitivity(weights, diagonal, terms);
        sum += score.sensitivity_score() + score.delta_error_per_byte()[1] + terms[1][3];
    }
    test::check(before == allocations.load());
    test::check(sum > 0);
}
