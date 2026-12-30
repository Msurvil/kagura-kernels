#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes = std::max<std::size_t>(bytes, 1);
    void* ptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(bytes, alignment);
#else
        ptr = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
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

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    constexpr std::size_t n = 8195;
    std::vector<float> w(n, 0.5f), g(n);
    std::vector<opt8bit::BFloat16> low(n);
    test::fill(g, 313);
    for (auto algorithm : test::algorithms) {
        for (auto threads : {1u, 4u}) {
            const opt8bit::Parameters p{.max_grad_norm = 2};
            const opt8bit::Execution e{threads, 2, opt8bit::Rounding::stochastic, 83};
            opt8bit::Optimizer optimizer(n, algorithm, p, e);
            opt8bit::Reference reference(n, algorithm, p);
            const auto before = calls.load();
            CHECK(before > 0);
            for (int step = 0; step < 32; ++step) {
                optimizer.step(w, g, 0.01f);
                optimizer.step(low, g, 0.01f);
                reference.step(w, g, 0.01f);
            }
            CHECK(before == calls.load());
        }
    }
}
