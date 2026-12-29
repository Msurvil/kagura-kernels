#include "check.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<bool> track{false};
std::atomic<std::size_t> calls{0};

void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (track.load(std::memory_order_relaxed)) calls.fetch_add(1, std::memory_order_relaxed);
    if (!n) n = 1;
    void* p;
    if (alignment) {
#ifdef _MSC_VER
        p = _aligned_malloc(n, alignment);
#else
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    } else {
        p = std::malloc(n);
    }
    if (!p) throw std::bad_alloc();
    return p;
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
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace adamw8;
    constexpr std::size_t n = 16391;
    std::vector<float> w(n, 0.4f), g(n, 0.25f);
    std::vector<BFloat16> bf(n, BFloat16::from_float(-0.5f));
    Config config;
    config.block_size = 2048;
    config.threads = 4;
    config.adam.max_grad_norm = 1;
    config.rounding = Rounding::stochastic;
    AdamW8 q(n, config), mixed(n, config);
    config.backend = Backend::scalar;
    config.threads = 1;
    AdamW8 serial(n, config);
    AdamW32 fp(n);
    track = true;
    for (int i = 0; i < 16; ++i) {
        q.step(w, g);
        mixed.step(bf, g);
        serial.step(w, g);
        fp.step(w, g);
    }
    track = false;
    check(calls == 0);
    check(mixed.steps() == 16 && q.steps() == 16 && serial.steps() == 16 && fp.steps() == 16);
}
