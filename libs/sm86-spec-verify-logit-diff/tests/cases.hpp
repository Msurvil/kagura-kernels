// SPDX-License-Identifier: MIT
#pragma once

#include <spec_verify/verify.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::exit(EXIT_FAILURE); \
} } while (false)

namespace cases {

using namespace spec_verify;
inline constexpr float masked = -std::numeric_limits<float>::infinity();

struct Data {
    int size, m, v;
    std::vector<float> target, draft;
    std::vector<std::int32_t> proposals;
    std::vector<std::uint8_t> slots;
    std::vector<Result> results;

    Data(int batch, int steps, int vocab)
        : size(batch), m(steps), v(vocab),
          target(std::size_t(size) * (m + 1) * v),
          draft(std::size_t(size) * m * v),
          proposals(std::size_t(size) * m), slots(proposals.size()), results(size) {
        for (std::size_t i = 0; i < slots.size(); ++i)
            slots[i] = static_cast<std::uint8_t>((63 - 7 * i) & 63);
    }

    Batch batch(Mode mode = Mode::sample, Format format = Format::probabilities) {
        return {target.data(), mode == Mode::sample ? draft.data() : nullptr, proposals.data(),
                results.data(), nullptr, size, m, v, mode, format, 0x45678234abcdef01ull,
                0x00000003fffffff0ull};
    }

    float* p(int i, int step) { return target.data() + (std::size_t(i) * (m + 1) + step) * v; }
    float* q(int i, int step) { return draft.data() + (std::size_t(i) * m + step) * v; }
};

// Distinct rows, non-power-of-two sizes, maxima tied across lanes, a controlled
// mix of prefix lengths, and different physical slots for each sequence.
inline void fill_parity(Data& d, Mode mode, Format format) {
    std::mt19937 rng(912713);
    for (int i = 0; i < d.size; ++i) {
        for (int j = 0; j <= d.m; ++j) {
            float* p = d.p(i, j);
            const int best = (i * 17 + j * 11) % d.v;
            for (int t = 0; t < d.v; ++t) p[t] = float(1 + rng() % 100);
            p[best] = 150;
            if (best + 33 < d.v) p[best + 33] = 150;
            if (j == d.m) continue;
            const bool mismatch = j == i % (d.m + 1);
            d.proposals[i * d.m + j] = (best + int(mismatch)) % d.v;
            float* q = d.q(i, j);
            for (int t = 0; t < d.v; ++t) q[t] = mismatch ? float(1 + rng() % 200) : p[t];
            if (mode == Mode::sample && mismatch && d.v > 1)
                p[(best + 1) % d.v] = 0;
        }
    }
    if (format == Format::logits) {
        for (auto* values : {&d.target, &d.draft})
            for (float& x : *values) x = x > 0 ? std::log(x) : masked;
    }
}

constexpr int trials = 100000;
constexpr int categories = 7;
constexpr int p_percent[] = {5, 10, 15, 20, 25, 25, 0};
constexpr int q_percent[] = {32, 25, 15, 3, 0, 5, 20};
constexpr int extra_percent[] = {25, 25, 20, 15, 10, 5, 0};

inline void generate_trials(Data& d, Format format) {
    // Generate proposals independently of the Philox stream under test.
    std::mt19937 engine(1409);
    auto convert = [=](int value) {
        if (format == Format::probabilities) return float(value);
        return value ? std::log(float(value)) : masked;
    };
    for (int i = 0; i < trials; ++i) {
        // Fix the mapping across standard libraries and avoid modulo bias.
        auto word = engine();
        while (word >= 4294967200u) word = engine();
        int pick = int(word % 100);
        int x = 0;
        while (pick >= q_percent[x]) pick -= q_percent[x++];
        d.proposals[i] = x;
        for (int j = 0; j < categories; ++j) {
            d.p(i, 0)[j] = convert(p_percent[j]);
            d.q(i, 0)[j] = convert(q_percent[j]);
            d.p(i, 1)[j] = convert(extra_percent[j]);
        }
    }
}

inline void check_trials(const Data& d) {
    std::array<int, categories> first{}, extra{};
    int accepted = 0;
    for (int i = 0; i < trials; ++i) {
        const auto r = d.results[i];
        CHECK(r.accepted_count == 0 || r.accepted_count == 1);
        CHECK(r.rollback_mask == (r.accepted_count ? 0u : 1u));
        CHECK(r.bonus_token >= 0 && r.bonus_token < categories);
        if (r.accepted_count) {
            ++first[d.proposals[i]];
            ++extra[r.bonus_token];
            ++accepted;
        } else {
            CHECK(p_percent[r.bonus_token] > q_percent[r.bonus_token]);
            ++first[r.bonus_token];
        }
    }
    auto statistic = [](const auto& observed, const int* weights, int count) {
        double chi = 0;
        for (int i = 0; i < categories; ++i) {
            const double expected = count * weights[i] / 100.0;
            if (expected == 0) CHECK(observed[i] == 0);
            else chi += (observed[i] - expected) * (observed[i] - expected) / expected;
        }
        return chi;
    };
    const double target_chi = statistic(first, p_percent, trials);
    const double bonus_chi = statistic(extra, extra_percent, accepted);
    std::printf("trials=%d accepted=%d target chi^2=%.6f bonus chi^2=%.6f\n",
                trials, accepted, target_chi, bonus_chi);
    // Six nonzero bins, 5 degrees of freedom. 0.001 upper-tail threshold.
    CHECK(target_chi < 20.515 && bonus_chi < 20.515);
    CHECK(std::abs(accepted - trials * 0.38) < 5 * std::sqrt(trials * 0.38 * 0.62));
}

} // namespace cases
