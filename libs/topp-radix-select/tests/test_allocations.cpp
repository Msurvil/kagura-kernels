// SPDX-License-Identifier: MIT
#include "topp_radix_select.hpp"

#include <array>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    auto* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    const std::size_t size = bytes ? bytes : 1;
    if (size > SIZE_MAX - (a - 1)) {
        throw std::bad_alloc{};
    }
    auto* p = std::aligned_alloc(a, ((size + a - 1) / a) * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace topp_radix_select;
    static std::array<float, 256000> logits;
    static std::array<token, 256000> output;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(i % 257) * 0.01f;
    }
    const auto before = allocations;
    const auto a = radix_select_topk<8>(logits, std::span{output}.first(1024));
    const auto b = radix_select_topk<11>(logits, 1024);
    const auto c = radix_select_topp(logits, 0.95);
    const auto written = copy_selected(logits, c, output);
    const auto d = radix_select_topp(logits, 1);
    return allocations != before || a.count != 1024 || a.last.token_id != b.last.token_id ||
           c.count == 0 || written != c.count || d.count != logits.size();
}
