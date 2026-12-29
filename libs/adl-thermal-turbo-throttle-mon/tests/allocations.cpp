// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <adl/thermal_simulator.hpp>

#include <cstddef>
#include <limits>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (void* ptr = std::malloc(n == 0 ? 1 : n)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#if defined(_WIN32)
    auto* ptr = _aligned_malloc(n, a);
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
    auto* ptr = std::aligned_alloc(a, ((n + a - 1) / a) * a);
#endif
    if (ptr) {
        return ptr;
    }
    throw std::bad_alloc();
}

void aligned_release(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    using namespace adl::thermal;
    const auto initial = allocations;
    ::operator delete(::operator new(32));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(allocations == initial + 2);

    const auto before = allocations;
    Controller c;
    Simulator sim;
    unsigned commits = 0;
    unsigned probes = 0;
    for (int i = 0; i < 200'000; ++i) {
        if (i % 4096 == 0) {
            c.reset();
            sim.reset();
        }
        const auto event = c.observe(sim.next(c.workers()));
        commits += event == Event::committed;
        probes += event == Event::probe_started;
        CHECK(c.metrics(c.best_workers()) != nullptr);
        CHECK(c.observe({0, 0, 0}) == Event::ignored);
    }
    CHECK(commits > 40 && probes > 1000);
    CHECK(before == allocations);
}
