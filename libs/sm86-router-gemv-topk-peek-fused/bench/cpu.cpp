// SPDX-License-Identifier: MIT
#include "../support/fixture.hpp"

#include <chrono>
#include <cstdio>

int main() {
    namespace rf = router_fused;
    fixture::Data data;
    data.randomize();
    rf::Mailbox mailbox{};
    constexpr int iterations = 10;
    std::puts("FP32 CPU reference, current + peek, K=6/8, mean us/layer");
    std::puts("mode          M    E    us/layer   first_id");
    for (const auto mode : {rf::ScoringMode::Softmax, rf::ScoringMode::SigmoidBias}) {
        for (int m : {1, 4, 8}) {
            for (int e : {64, 256, 384}) {
                const auto r = data.request(m, e, 8, mode);
                if (!rf::route_cpu(r, mailbox)) {
                    return 1;
                }
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < iterations; ++i) {
                    if (!rf::route_cpu(r, mailbox)) {
                        return 1;
                    }
                }
                const auto elapsed = std::chrono::steady_clock::now() - start;
                const double us = std::chrono::duration<double, std::micro>(elapsed).count();
                std::printf("%-12s %2d  %3d  %10.2f   %u\n",
                            mode == rf::ScoringMode::Softmax ? "softmax" : "sigmoid_bias",
                            m, e, us / iterations, static_cast<unsigned>(mailbox.routes[0].expert_id));
            }
        }
    }
    return mailbox.acquire() == 18 * (iterations + 1) ? 0 : 1;
}
