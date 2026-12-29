#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};

void* allocate_bytes(std::size_t bytes, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (bytes == 0) bytes = 1;
    void* ptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(bytes, alignment);
#else
        const auto rounded = (bytes + alignment - 1) / alignment * alignment;
        ptr = std::aligned_alloc(alignment, rounded);
#endif
    }
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return ::allocate_bytes(n); }
void* operator new[](std::size_t n) { return ::allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::allocate_bytes(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    namespace mq = moe_quant;
    constexpr std::size_t m = 64, h = 8192;
    const auto fp = test::input<float>(5 * 5121);
    const auto bf = test::input<mq::BFloat16>(m * h);
    mq::ParallelQuantDispatcher pool(8);
    mq::ParallelQuantDispatcher serial(1, mq::Backend::scalar);
    const auto baseline = calls.load();
    test::check(baseline > 0);
    for (unsigned step = 0; step < 64; ++step) {
        const mq::CacheKey key{19, step, ~std::uint64_t{0}};
        (void)pool.quantize(std::span(bf).first(h), 1, h);
        (void)pool.quantize(fp, 5, 5121);
        (void)pool.quantize_cached(key, bf, m, h);
        (void)pool.quantize_cached(key, bf, m, h);
        pool.invalidate_cache();
        (void)serial.quantize(fp, 5, 5121);
        (void)mq::quantize_block(std::span(bf).first(31));
    }
    test::check(pool.stats().quantized_batches == 192 && pool.stats().cache_hits == 64);
    test::check(calls.load() == baseline);
}
