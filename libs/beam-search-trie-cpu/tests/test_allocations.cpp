// SPDX-License-Identifier: MIT
#include "beam_search_trie_cpu/beam_search.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;
}

void* operator new(std::size_t n) {
    ++calls;
    if (void* p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(n ? n : 1, a);
#else
    void* p = std::aligned_alloc(a, n ? ((n - 1) / a + 1) * a : a);
#endif
    if (p) {
        return p;
    }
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
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace beam_search;
    constexpr unsigned width = 8, vocab = 2 * width, steps = 32;
    BeamSearchState state({width, steps, 16, 0, 0.6, 3});
    std::array<float, width * vocab> rows{};
    std::array<Candidate, width * vocab> top{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto token = static_cast<Token>(i % vocab);
        rows[i] = token ? -0.01f * static_cast<float>(token) : -10.0f;
        top[i] = {token, rows[i]};
    }
    std::array<Token, steps> output{};
    const auto before = calls;
    for (unsigned trial = 0; trial < 8; ++trial) {
        state.reset();
        for (unsigned i = 1; i <= steps; ++i) {
            const auto result = trial % 2 ? state.step_topk(top, vocab) : state.step(rows, vocab);
            if (result.next_token.size() != width || state.steps() != i) {
                return 1;
            }
            for (auto h : state.live()) {
                if (state.reconstruct_sequence(h.id, output) != i) {
                    return 1;
                }
            }
            for (auto h : state.finished()) {
                if (state.reconstruct_sequence(h.id, output) != h.length) {
                    return 1;
                }
            }
        }
        if (!state.should_stop()) {
            return 1;
        }
    }
    const auto delta = calls - before;
    std::printf("%zu allocations in %u steps\n", delta, 8 * steps);
    return before > 0 && delta == 0 ? 0 : 1;
}
