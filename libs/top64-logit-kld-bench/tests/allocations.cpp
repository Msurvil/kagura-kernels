// SPDX-License-Identifier: MIT
#include "top64/top64.hpp"

#include <cstdlib>
#include <new>
#include <stdexcept>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
thread_local bool counting = false;
thread_local std::size_t allocations = 0;

void* allocate(std::size_t size, std::size_t align = 0) {
    if (counting) ++allocations;
    if (!size) size = 1;
    void* p;
    if (align == 0) p = std::malloc(size);
#ifdef _WIN32
    else p = _aligned_malloc(size, align);
#else
    else {
        if (size > std::numeric_limits<std::size_t>::max() - (align - 1)) throw std::bad_alloc();
        p = std::aligned_alloc(align, (size + align - 1) & ~(align - 1));
    }
#endif
    if (!p) throw std::bad_alloc();
    return p;
}
void release_aligned(void* p) noexcept {
#ifdef _WIN32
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
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return allocate(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t& tag) noexcept {
    return ::operator new(n, tag);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return allocate(n, static_cast<std::size_t>(a)); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& tag) noexcept {
    return ::operator new(n, a, tag);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_aligned(p); }

int main() {
    using namespace top64;
    constexpr std::uint32_t n = 32769;
    std::vector<float> p(n), q(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        p[i] = static_cast<float>(i % 131) / 10;
        q[i] = static_cast<float>(i % 103) / 10;
    }
    counting = true;
    ::operator delete(::operator new(12));
    void (*volatile release)(void*) noexcept = ::operator delete;
    release(::operator new(12, std::nothrow));
    ::operator delete[](::operator new[](12, std::align_val_t{64}), std::align_val_t{64});
    counting = false;
    if (allocations != 3) throw std::runtime_error("counter self-test failed");
    for (const auto backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) continue;
        allocations = 0;
        counting = true;
        const auto a = extract_topk_record(p, 11, backend);
        const auto b = extract_topk_record(q, 11, backend);
        counting = false;
        if (allocations) throw std::runtime_error("extraction allocated");
        counting = true;
        const auto result = compare_sparse_records(a, b, n, 0, backend);
        counting = false;
        if (allocations || !(result.kl > 0)) throw std::runtime_error("comparison allocated or invalid");
    }
}
