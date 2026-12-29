#include <vnni_iq/dispatcher.hpp>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::atomic<bool> watching{false};
std::atomic<unsigned> allocations{0};

void* checked(void* p) {
    if (watching.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

// Global hooks also observe calls from the persistent worker threads.
void* operator new(std::size_t n) { return checked(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t align) {
    const auto a = static_cast<std::size_t>(align);
#if defined(_MSC_VER)
    return checked(_aligned_malloc(n ? n : 1, a));
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, n ? n : 1) != 0) throw std::bad_alloc();
    return checked(p);
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace vnni_iq;
    std::array<Q8K, 1> x{};
    x[0].d = 1;
    x[0].qs[0] = 1;
    x[0].bsums[0] = 1;
    std::array<std::byte, 66 * 101> two{};
    std::array<std::byte, 50 * 103> one{};
    std::array<float, 101> a{};
    std::array<float, 103> b{};
    for (std::size_t i = 0; i < a.size(); ++i) two[66 * i + 1] = std::byte{0x3c};
    for (std::size_t i = 0; i < b.size(); ++i) one[50 * i + 1] = std::byte{0x3c};
    const std::array batch{Expert{Format::iq2_xxs, two, a}, Expert{Format::iq1_s, one, b}};
    // Check the hooks themselves before auditing the very first run and reuse.
    watching = true;
    ::operator delete(::operator new(64));
    watching = false;
    if (allocations.exchange(0) != 1) return 2;
    for (auto backend : {Backend::scalar, Backend::avx2, Backend::avx_vnni}) {
        if (!supported(backend)) continue;
        Dispatcher pool(4, 5, backend);
        bool correct = true;
        watching = true;
        for (unsigned i = 0; i < 100; ++i) {
            a.fill(0);
            b.fill(0);
            if (pool.run(batch, x) != Status::ok) correct = false;
            for (float v : a) if (v != 1) correct = false;
            for (float v : b) if (v != -0.875f) correct = false;
        }
        watching = false;
        if (!correct) return 3;
    }
    std::printf("C++ allocations during run: %u\n", allocations.load());
    return allocations.load() != 0;
}
