// SPDX-License-Identifier: MIT
#pragma once

#include "dual_lora/dual_lora.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace workload {
using namespace dual_lora;

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

enum class Mask { all, mixed, none };
inline constexpr std::array masks{Mask::all, Mask::mixed, Mask::none};
inline constexpr std::array types{DType::fp16, DType::bf16, DType::fp32};
inline constexpr std::array<unsigned, routes_per_token> ids{0, 7, 31, 32, 33, 64};

struct Samples {
    std::uint32_t state;
    float next(float amplitude) {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>(state >> 8) - 8388608) * (amplitude / 8388608);
    }
};

struct Weights {
    DType type;
    std::vector<std::uint16_t> narrow;
    std::vector<float> wide;

    Weights(DType dtype, std::size_t count, std::uint32_t seed, float amplitude) : type(dtype) {
        Samples s{seed};
        if (type == DType::fp32) {
            wide.resize(count);
            for (auto& value : wide) value = s.next(amplitude);
        } else {
            narrow.resize(count);
            for (auto& value : narrow) {
                const float f = s.next(amplitude);
                value = type == DType::fp16 ? to_fp16(f) : to_bf16(f);
            }
        }
    }

    AdapterView view() const {
        if (type == DType::fp32) return {wide.data(), wide.size(), type};
        return {narrow.data(), narrow.size(), type};
    }
};

struct Workload {
    unsigned tokens;
    unsigned rank;
    Weights a;
    Weights b;
    std::array<Slot, 65> slots{};
    std::array<std::uint32_t, mask_words(65)> words{};
    std::vector<std::uint32_t> routes;
    std::vector<float> x;
    std::vector<float> base;
    std::vector<float> out;

    Workload(unsigned m, unsigned r, DType at = DType::fp16, DType bt = DType::fp16)
        : tokens(m), rank(r), a(at, routes_per_token * hidden * rank, 3, 0.03125f),
          b(bt, routes_per_token * intermediate * rank, 5, 0.125f),
          routes(tokens * routes_per_token), x(tokens * hidden), base(routes.size() * intermediate) {
        Samples s{11};
        for (auto& f : x) f = s.next(0.25f);
        for (auto& f : base) f = s.next(0.5f);
        out = base;
        for (unsigned j = 0; j < routes_per_token; ++j) {
            slots[ids[j]] = {j * rank * hidden, (routes_per_token - 1 - j) * rank * intermediate,
                             (static_cast<float>(j) - 2.5f) * 0.5f};
        }
        for (unsigned t = 0; t < tokens; ++t) {
            for (unsigned j = 0; j < routes_per_token; ++j) {
                routes[t * routes_per_token + j] = ids[(j + t) % routes_per_token];
            }
        }
        set_mask(Mask::all);
    }

    void set_mask(Mask mode) {
        words.fill(0);
        for (unsigned j = 0; j < routes_per_token; ++j) {
            if (mode == Mask::all || (mode == Mask::mixed && j % 2 == 0)) {
                const auto id = ids[j];
                words[id / 32] |= 1u << (id % 32);
            }
        }
    }

    Problem problem() {
        return {tokens, rank, {{slots.data(), slots.size()}, {words.data(), words.size()}, 32},
                a.view(), b.view(), {routes.data(), routes.size()}, {x.data(), x.size()},
                {out.data(), out.size()}};
    }
};

// Dyadic data with a closed-form answer independent of both implementations.
inline Workload exact_workload(unsigned rank) {
    Workload w(8, rank, DType::fp32, DType::fp32);
    std::fill(w.x.begin(), w.x.end(), 0.0f);
    std::fill(w.a.wide.begin(), w.a.wide.end(), 0.0f);
    std::fill(w.base.begin(), w.base.end(), -1.25f);
    for (unsigned t = 0; t < w.tokens; ++t) {
        w.x[t * hidden] = static_cast<float>(t + 1);
        w.x[(t + 1) * hidden - 1] = -0.25f;
    }
    for (unsigned j = 0; j < routes_per_token; ++j) {
        const auto& slot = w.slots[ids[j]];
        for (unsigned k = 0; k < rank; ++k) {
            const auto first = slot.a_offset + k * hidden;
            w.a.wide[first] = static_cast<float>((j + 1) * (k + 1));
            w.a.wide[first + hidden - 1] = static_cast<float>(k + 1);
            for (unsigned i = 0; i < intermediate; ++i) {
                w.b.wide[slot.b_offset + k * intermediate + i] =
                    static_cast<float>((6 - j) * (i % 4) * (k % 2 + 1)) * 0.125f;
            }
        }
    }
    return w;
}

inline void check_exact(const Workload& w) {
    // Sum (k+1) * (k%2+1) in pairs, giving 3n^2 + 2n.
    const unsigned n = w.rank / 2;
    const unsigned factor = 3 * n * n + 2 * n;
    for (unsigned row = 0; row < w.routes.size(); ++row) {
        const unsigned t = row / routes_per_token;
        const unsigned j = (row + t) % routes_per_token;
        const float dot = static_cast<float>((t + 1) * (j + 1)) - 0.25f;
        const float alpha = (static_cast<float>(j) - 2.5f) * 0.5f;
        for (unsigned i = 0; i < intermediate; ++i) {
            const float value = -1.25f + alpha * dot *
                static_cast<float>(factor * (6 - j) * (i % 4)) * 0.125f;
            require(value == w.out[row * intermediate + i], "incorrect exact result");
        }
    }
}

inline std::vector<float> expected(Workload& w) {
    auto result = w.base;
    auto p = w.problem();
    p.out_f32 = {result.data(), result.size()};
    require(oracle(p) == Status::ok, "FP64 oracle rejected workload");
    return result;
}

inline float compare(const Workload& w, const std::vector<float>& reference) {
    float worst = 0;
    for (std::size_t row = 0; row < w.routes.size(); ++row) {
        const auto id = w.routes[row];
        const bool enabled = ((w.words[id / 32] >> (id % 32)) & 1u) != 0;
        for (std::size_t i = row * intermediate; i < (row + 1) * intermediate; ++i) {
            if (!enabled) {
                require(std::bit_cast<unsigned>(w.out[i]) == std::bit_cast<unsigned>(w.base[i]),
                        "inactive row modified");
            } else {
                const float diff = std::abs(w.out[i] - reference[i]);
                require(std::isfinite(diff), "nonfinite error");
                worst = std::max(worst, diff);
            }
        }
    }
    require(worst < 1e-3f, "max_abs_err >= 1e-3");
    return worst;
}

}  // namespace workload
