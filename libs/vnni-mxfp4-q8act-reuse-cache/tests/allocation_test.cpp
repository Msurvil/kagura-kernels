// SPDX-License-Identifier: MIT
#include <mxfp4/q8_cache.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    ++allocations;
    if (!n) n = 1;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(n);
    } else {
#if defined(_WIN32)
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw std::bad_alloc{};
        p = std::aligned_alloc(alignment, (n + alignment - 1) & ~(alignment - 1));
#endif
    }
    if (!p) throw std::bad_alloc{};
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

#if defined(MXFP4_WRAP_ALLOC)
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
void* __wrap_malloc(std::size_t n) {
    ++allocations;
    return __real_malloc(n);
}
void* __wrap_calloc(std::size_t n, std::size_t s) {
    ++allocations;
    return __real_calloc(n, s);
}
void* __wrap_realloc(void* p, std::size_t n) {
    ++allocations;
    return __real_realloc(p, n);
}
void* __wrap_aligned_alloc(std::size_t a, std::size_t n) {
    ++allocations;
    return __real_aligned_alloc(a, n);
}
}
#endif

int main() {
    using namespace mxfp4;
    const auto initial = allocations.load();
    ::operator delete(::operator new(7));
    if (initial == allocations.load()) return 1;

    constexpr std::size_t width = 1027, pitch = (width + 31) / 32, rows = 9;
    std::array<float, max_tokens * width> input{};
    std::array<BlockQ8_32, max_tokens * pitch> storage{};
    std::array<BlockMXFP4, rows * pitch> weights{};
    std::array<float, max_tokens * rows> output{};
    input.fill(127);
    for (auto& w : weights) {
        w.e8m0 = 127;
        w.qs.fill(0x22);
    }

    // Include cold dispatch, every supported backend, a partial block and repeated reads.
    const auto start = allocations.load();
    for (auto backend : {Backend::automatic, Backend::scalar, Backend::avx2, Backend::avx_vnni}) {
        if (!available(backend)) continue;
        for (std::size_t m = 1; m <= max_tokens; ++m) {
            const auto count = required_blocks(m, width);
            const auto cache = quantize_once(input, m, width, storage, backend);
            if (!cache || cache.blocks().size() != count || cache.token(m - 1).size() != pitch)
                return 2;
            for (int expert = 0; expert < 16; ++expert) {
                if (!cache.apply_expert(weights, rows, output)) return 3;
                if (output[m * rows - 1] != static_cast<float>(width * 127)) return 4;
                if (!cache.subbatch(m - 1).apply_expert(weights, rows, output)) return 6;
            }
        }
    }
    const auto count = allocations.load() - start;
    std::printf("Allocations during quantization and reuse: %zu\n", count);
    return count == 0 ? 0 : 5;
}
