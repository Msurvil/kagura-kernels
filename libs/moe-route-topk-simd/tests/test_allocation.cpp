// SPDX-License-Identifier: MIT
// Keep allocation instrumentation out of the numerical tests and their oracle.
#include "moe_route/route.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(std::max(bytes, std::size_t{1}))) return p;
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
#ifdef _MSC_VER
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    void* p = std::aligned_alloc(a, ((bytes ? bytes : 1) + a - 1) / a * a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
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
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return allocate(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    return ::operator new(n, std::nothrow);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return allocate_aligned(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return ::operator new(n, a, std::nothrow);
}

int main() {
    using namespace moe_route;
    using std::size_t;
    std::array<float, 32 * 256> x{};
    std::array<float, 256> bias{};
    std::array<float, 260> scores{};
    std::array<GroupScore, 64> groups{};
    std::array<Route, 32 * 32> output{};
    std::array<size_t, 257> offsets{};
    std::array<std::uint32_t, 32 * 32> indices{};
    const Workspace work{scores, groups};
    const size_t before = allocations;
    for (Backend backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        if (!backend_available(backend)) continue;
        for (size_t k : {8u, 32u}) {
            auto routes = std::span(output).first(k * 32);
            if (route_softmax_topk_batch(x, 32, {k}, routes, work, backend) != Status::Ok) return 1;
            for (size_t m : {2u, 4u}) {
                if (route_sigmoid_grouped_topk_batch(x, 32, {k}, {64, 32, m}, bias,
                                                     routes, work, backend) != Status::Ok) return 1;
            }
            if (build_expert_csr(routes, 32, k, 256, offsets, indices) != Status::Ok) return 1;
        }
    }
    return allocations == before ? 0 : 1;
}
