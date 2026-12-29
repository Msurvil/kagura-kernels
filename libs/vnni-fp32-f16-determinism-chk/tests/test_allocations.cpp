#include "test.hpp"

#include <array>
#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

using namespace parity;
namespace {
std::atomic<unsigned> allocations{};
}

void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(n ? n : 1, a);
#else
    void* p = std::aligned_alloc(a, n ? ((n + a - 1) / a) * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    constexpr std::size_t m = 8, k = 127, blocks = blocks_for(k);
    std::array<float, m * k> w{};
    std::array<float, k> x{};
    std::array<Fp16, k> h{};
    std::array<Bf16, k> b{};
    std::array<WeightBlock, blocks * m> qw{};
    std::array<ActivationBlock, blocks> qx{};
    std::array<double, m> gold{};
    std::array<float, m> out{}, scratch{};
    std::array<std::size_t, 1> counts{1};
    MetricsWorkspace metrics;
    metrics.reserve(m);
    DeterminismGate gate;
    const auto initial = allocations.load();
    for (int r = 0; r < 4; ++r) {
        generate(Pattern::normal, 45 + r, w, x);
        for (std::size_t i = 0; i < m; ++i)
            pack_weights(std::span{w}.subspan(i * k, k), std::span{qw}.subspan(i * blocks, blocks));
        pack_activations(x, qx);
        gold_gemv(w, x, gold);
        gemv(w, x, out);
        CHECK(dot(h, h) == 0 && dot(b, b) == 0);
        const auto repeat = check_repeatability(out, scratch, counts, 3, [&](auto y, auto) {
            gemv(qw, qx, y);
        });
        const auto scores = metrics.evaluate(gold, out, 3);
        CHECK(gate.assess(Kernel::int8, scores, repeat).metrics.finite_pairs == m);
    }
    CHECK(allocations.load() == initial);
}
