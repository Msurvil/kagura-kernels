#include "check.hpp"
#include "prompt_skip/estimate.hpp"
#include "prompt_skip/gate.hpp"
#include "prompt_skip/rows.hpp"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};
}

void* operator new(std::size_t n) {
    ++calls;
    if (void* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#ifdef _MSC_VER
    void* p = _aligned_malloc(n, a);
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc();
    }
    void* p = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    constexpr std::size_t n = 4096;
    constexpr std::size_t w = 13;
    std::vector<float> x(n * w), d(n * w, 1.0f), p(n * 4, 0.25f), packed(n * w);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(i % 101);
    }
    const prompt_skip::Features f{w, 4, x, p, d};
    for (auto backend : {prompt_skip::Backend::automatic, prompt_skip::Backend::scalar}) {
        const auto before = calls.load();
        prompt_skip::Gate gate({}, n, backend);
        const auto initialized = calls.load();
        CHECK(initialized > before);
        for (std::size_t l = 0; l < 32; ++l) {
            const auto plan = gate.route(n, l, f);
            auto selected = std::span(packed).first(plan.indices.size() * w);
            prompt_skip::compact_rows<float>(plan.indices, w, x, selected);
            prompt_skip::scatter_rows<float>(plan.indices, w, selected, x);
            const auto costs = prompt_skip::estimate(plan.keep_mask, {{}, {10, 25}, 3});
            CHECK((costs.gated.flops < costs.dense.flops) == (l >= 16));
        }
        CHECK(calls.load() == initialized);
    }
}
