// SPDX-License-Identifier: MIT
#include "sampler_warp/sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace sampler_warp;

struct Input {
    std::vector<float> logits;
    std::array<TokenId, 256> history{};
};

std::array<Input, 8> make_inputs(std::size_t vocab_size) {
    Philox rng(42);
    std::array<Input, 8> inputs;
    for (auto& input : inputs) {
        input.logits.resize(vocab_size);
        for (auto& x : input.logits) {
            for (int j = 0; j < 6; ++j) {
                x += rng.uniform_float();
            }
            x = (x - 3) * 3;
        }
        auto& h = input.history;
        for (auto& id : h) {
            id = static_cast<TokenId>(rng.next_u32() % vocab_size);
        }
        // Force a repeated suffix whose continuation is a competitive logit.
        const auto best = std::max_element(input.logits.begin(), input.logits.end());
        h[224] = static_cast<TokenId>(best - input.logits.begin());
        std::copy_n(h.begin() + 221, 3, h.end() - 3);
    }
    return inputs;
}

void measure(const std::array<Input, 8>& inputs, const char* name, const SamplingParams& params) {
    const auto vocab_size = inputs.front().logits.size();
    SamplerWorkspace workspace(vocab_size);
    Philox rng(123);
    std::uint64_t checksum = 0;
    const auto run = [&](std::size_t tokens) {
        for (std::size_t i = 0; i < tokens; ++i) {
            const auto& in = inputs[i % inputs.size()];
            const auto s = workspace.sample(in.logits, in.history, params, rng);
            if (s.token_id == invalid_token) {
                std::abort();
            }
            checksum += s.token_id;
        }
    };

    run(2 * inputs.size());
    const std::size_t tokens = 4194304 / vocab_size;
    using Clock = std::chrono::steady_clock;
    std::array<double, 7> times{};
    for (auto& t : times) {
        const auto start = Clock::now();
        run(tokens);
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        t = elapsed.count() / static_cast<double>(tokens);
    }
    std::sort(times.begin(), times.end());
    std::cout << std::setw(7) << vocab_size << std::setw(12) << name << std::fixed
              << std::setprecision(2) << std::setw(13) << times[times.size() / 2]
              << std::setw(15) << checksum << '\n';
}
} // namespace

int main() {
    SamplingParams greedy;
    greedy.temperature = 0;
    SamplingParams standard;
    standard.temperature = 0.8;
    standard.top_k = 40;
    standard.top_p = 0.95;
    standard.min_p = 0.05;
    SamplingParams full = standard;
    full.penalties = {1.1, 0.1, 0.2, 128};
    full.dry = {0.8, 1.75, 2, 256};
    full.typical_p = 0.9;
    full.xtc_probability = 0.5;
    full.xtc_threshold = 0.1;

    std::cout << "  vocab    pipeline     us/token       checksum\n";
    for (const auto vocab_size : {32768u, 131072u}) {
        const auto inputs = make_inputs(vocab_size);
        measure(inputs, "greedy", greedy);
        measure(inputs, "standard", standard);
        measure(inputs, "full", full);
    }
}
