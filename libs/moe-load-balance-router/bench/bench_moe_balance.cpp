// SPDX-License-Identifier: MIT
#include <moe_load_balance_router/router.hpp>

#include "../support/storage.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using moe::Index;
using moe::Policy;

template<class Operation>
double median_us(Operation operation) {
    using Clock = std::chrono::steady_clock;
    const auto measure = [&](Index batches) {
        const auto start = Clock::now();
        for (Index i = 0; i < batches; ++i) {
            operation();
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    Index batches = 1;
    while (measure(batches) < 5000.0) {
        batches *= 2;
    }
    std::array<double, 7> samples{};
    for (double& sample : samples) {
        sample = measure(batches) / static_cast<double>(batches);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run(Index tokens, Index experts) {
    constexpr Index k = 8;
    constexpr Index ranks = 8;
    const Index n = tokens * k;
    support::Storage storage(n, experts, ranks);
    const auto buffers = storage.buffers();
    std::vector<Index> ids(n), source(tokens);
    std::vector<float> weights(n, 1.0F / static_cast<float>(k));
    std::vector<float> outputs(n), gathered(tokens);
    std::mt19937 random(42);
    for (Index t = 0; t < tokens; ++t) {
        source[t] = t % ranks;
        auto choices = std::span(ids).subspan(t * k, k);
        for (Index j = 0; j < k; ++j) {
            auto prior = choices.first(j);
            Index e;
            do {
                e = random() % experts;
            } while (std::find(prior.begin(), prior.end(), e) != prior.end());
            choices[j] = e;
            outputs[t * k + j] = static_cast<float>(t * k + j + 1);
        }
    }
    const moe::Routes routes{ids, weights, source};
    for (Policy policy : {Policy::DROPLESS_MEGABLOCKS, Policy::DROP_OVERFLOW,
                          Policy::REROUTE_OVERFLOW}) {
        const moe::Batch batch{tokens, k, experts, ranks, 1.0, policy};
        moe::DispatchResult result;
        const double pack = median_us([&] {
            result = pack_moe_dispatch(batch, routes, buffers);
            if (result.status != moe::Status::ok) {
                std::abort();
            }
        });
        const auto active = std::span(outputs).first(result.packed);
        const double unpermute = median_us([&] {
            if (moe::gather_weighted_sum(active, 1, k, buffers.unpermute,
                                         buffers.packed_weights, gathered) != moe::Status::ok) {
                std::abort();
            }
        });
        const char* name = policy == Policy::DROPLESS_MEGABLOCKS ? "dropless" :
                           policy == Policy::DROP_OVERFLOW ? "drop" : "reroute";
        std::cout << std::setw(5) << tokens << std::setw(5) << experts << std::setw(10) << name
                  << std::setw(8) << result.packed << std::setw(12) << pack
                  << std::setw(12) << unpermute << '\n';
    }
}

} // namespace

int main() {
    std::cout << "K=8 EP=8 factor=1 width=1, median us/batch\n"
              << "    T    E    policy  packed        pack   unpermute\n"
              << std::fixed << std::setprecision(3);
    for (Index tokens : {16u, 128u, 1024u}) {
        for (Index experts : {64u, 256u}) {
            run(tokens, experts);
        }
    }
}
