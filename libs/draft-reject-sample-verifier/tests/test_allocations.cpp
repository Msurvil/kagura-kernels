#include "test.hpp"

#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, bytes ? bytes : 1) != 0) {
        throw std::bad_alloc();
    }
#endif
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    constexpr std::size_t n = 1025;
    std::mt19937_64 rng(777);
    std::array<double, n> logits;
    for (double& x : logits) {
        x = dr::uniform01(rng);
    }
    for (auto backend : {dr::Backend::scalar, dr::Backend::automatic}) {
        const auto before = allocations;
        dr::Sampler sampler(n, backend);
        std::array target{dr::Distribution(n), dr::Distribution(n)};
        std::array draft{dr::Distribution(n)};
        std::array<dr::Token, 1> proposal{0};
        logits[0] = 0.0;
        const auto prepared = allocations;
        CHECK(prepared > before);
        for (int i = 0; i < 200; ++i) {
            target[0].assign_weights(logits);
            sampler.filter(logits, target[1], {0.8, 0, 0.95});
            sampler.filter(logits, draft[0], {1.1, 64, 0.8});
            CHECK(sampler.prepare_residual(target[0], draft[0]) > 0.0);
            CHECK(sampler.draw(dr::uniform01(rng)) < n);
            CHECK(dr::verify_greedy(proposal, target).bonus < n);
            CHECK(sampler.verify(proposal, std::span(target).first(1), target, rng).accepted == 1);
            draft[0].assign_weights(std::array<double, n>{1.0});
            CHECK(sampler.verify(proposal, draft, target, rng).accepted == 0);
        }
        CHECK(allocations == prepared);
    }
}
