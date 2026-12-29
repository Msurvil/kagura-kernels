// SPDX-License-Identifier: MIT
#include "data.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> allocations{0};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto n = static_cast<std::size_t>(align);
#ifdef _MSC_VER
    auto p = _aligned_malloc(bytes ? bytes : 1, n);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - n) throw std::bad_alloc();
    auto p = std::aligned_alloc(n, bytes ? (bytes + n - 1) / n * n : n);
#endif
    if (!p) throw std::bad_alloc();
    return p;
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
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    sample::Data data;
    data.generate();
    std::vector<float> expanded(wkv::weight_count);
    const unsigned before = allocations.load();
    if (before == 0) return 2;
    for (int m : {1, wkv::max_tokens}) {
        auto r = data.view(m);
        if (wkv::reference(r) != wkv::Status::success ||
            wkv::fused(r) != wkv::Status::success ||
            wkv::separate(r, expanded) != wkv::Status::success) return 1;
    }
    return allocations.load() == before ? 0 : 1;
}
