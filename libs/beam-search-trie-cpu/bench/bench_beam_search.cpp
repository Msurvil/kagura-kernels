// SPDX-License-Identifier: MIT
#include "beam_search_trie_cpu/beam_search.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace beam_search;
using Clock = std::chrono::steady_clock;
constexpr unsigned vocab = 32768;
constexpr unsigned steps = 64;
constexpr unsigned batches = 8;

struct Batch {
    std::vector<float> full;
    std::vector<Candidate> top;
};

using Inputs = std::array<Batch, batches>;

Inputs make_inputs(unsigned width) {
    Inputs inputs;
    std::mt19937 rng(32768 + width);
    std::vector<Candidate> row(vocab);
    for (auto& batch : inputs) {
        batch.full.reserve(width * vocab);
        batch.top.reserve(width * 2 * width);
        for (unsigned b = 0; b < width; ++b) {
            // Suppress EOS for steady-state measurements with B live rows.
            row[0] = {0, -std::numeric_limits<float>::infinity()};
            double sum = 0;
            for (Token t = 1; t < vocab; ++t) {
                const float logit = -static_cast<float>(rng() % 1000000) * 0.00001f;
                row[t] = {t, logit};
                sum += std::exp(logit);
            }
            const float log_sum = static_cast<float>(std::log(sum));
            for (auto& candidate : row) {
                candidate.log_prob -= log_sum;
                batch.full.push_back(candidate.log_prob);
            }
            const auto end = row.begin() + 2 * width;
            std::partial_sort(row.begin(), end, row.end(), [](Candidate a, Candidate c) {
                if (a.log_prob != c.log_prob) {
                    return a.log_prob > c.log_prob;
                }
                return a.token < c.token;
            });
            batch.top.insert(batch.top.end(), row.begin(), end);
        }
    }
    return inputs;
}

void check_parity(Config cfg, const Inputs& inputs) {
    BeamSearchState dense(cfg), sparse(cfg);
    for (unsigned i = 0; i <= steps; ++i) {
        const auto& batch = inputs[i % batches];
        const auto a = dense.step(batch.full, vocab);
        const auto b = sparse.step_topk(batch.top, 2 * cfg.beam_width);
        if (a.next_token.size() != cfg.beam_width ||
            !std::ranges::equal(a.next_token, b.next_token) ||
            !std::ranges::equal(a.parent_beam_idx, b.parent_beam_idx) ||
            dense.live().front().log_prob != sparse.live().front().log_prob) {
            throw std::runtime_error("benchmark input parity check failed");
        }
    }
}

template<bool Sparse>
double measure(Config cfg, const Inputs& inputs) {
    BeamSearchState state(cfg);
    auto decode = [&](const Batch& batch) {
        if constexpr (Sparse) {
            state.step_topk(batch.top, 2 * cfg.beam_width);
        } else {
            state.step(batch.full, vocab);
        }
    };
    constexpr unsigned repeats = Sparse ? 32 : 1;
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        for (unsigned trial = 0; trial < repeats; ++trial) {
            state.reset();
            decode(inputs[0]);  // Expand the single root outside the timed region.
            const auto start = Clock::now();
            for (unsigned i = 1; i <= steps; ++i) {
                decode(inputs[i % batches]);
            }
            const auto elapsed = Clock::now() - start;
            if (state.steps() != steps + 1 || state.live().size() != cfg.beam_width) {
                throw std::runtime_error("benchmark did not reach its horizon");
            }
            sample += std::chrono::duration<double, std::micro>(elapsed).count();
        }
        sample /= repeats * steps;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

int main() {
    std::printf("vocab = %u, median us/step over 7 samples\n", vocab);
    std::printf("  width       full     top-2B\n");
    for (unsigned width : {4u, 8u, 16u}) {
        const Config config{width, steps + 1, width, 0, 0.6};
        const auto inputs = make_inputs(width);
        check_parity(config, inputs);
        const auto dense = measure<false>(config, inputs);
        const auto sparse = measure<true>(config, inputs);
        std::printf("%7u %10.2f %10.2f\n", width, dense, sparse);
    }
}
