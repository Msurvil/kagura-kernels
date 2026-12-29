// SPDX-License-Identifier: MIT
#pragma once

#include <lmhead/lmhead.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace lmhead::detail {

struct Inputs {
    const Q8_0* quantized;
    const BF16* bfloat;
    const float* states;
    const Q8_0* packed_states;
    std::size_t batch;
    std::size_t vocab;
    const float* state_scales;
};

inline bool better(Token a, Token b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

// A min-heap with the worst surviving candidate at its root. The normalizer
// has a separate lifetime from the heap and includes even rejected tokens.
struct alignas(64) Partial {
    std::array<Token, top_k> heap;
    std::size_t used;
    double peak;
    double mass;
    bool valid;

    void reset() noexcept {
        used = 0;
        peak = -std::numeric_limits<double>::infinity();
        mass = 0;
        valid = true;
    }

    void retain(Token t) noexcept {
        if (used < top_k) {
            heap[used++] = t;
            std::push_heap(heap.begin(), heap.begin() + used, better);
        } else if (better(t, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap.back() = t;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    }

    void add_mass(double maximum, double sum) noexcept {
        if (maximum > peak) {
            mass = mass * std::exp(peak - maximum) + sum;
            peak = maximum;
        } else {
            mass += sum * std::exp(maximum - peak);
        }
    }

    void add(std::size_t id, float logit) noexcept {
        if (!std::isfinite(logit)) {
            valid = false;
            return;
        }
        add_mass(logit, 1.0);
        retain({static_cast<std::uint32_t>(id), logit});
    }

    void merge(const Partial& part) noexcept {
        if (part.used == 0) return;
        add_mass(part.peak, part.mass);
        for (std::size_t i = 0; i < part.used; ++i) retain(part.heap[i]);
    }

    void finish(Result& out) noexcept {
        std::sort_heap(heap.begin(), heap.end(), better);
        out.top = heap;
        out.logsumexp = peak + std::log(mass);
    }
};

using Kernel = void(const Inputs&, std::size_t begin, std::size_t end, Partial*) noexcept;
Kernel scalar;
Kernel avx2;
Kernel vnni;

} // namespace lmhead::detail
