// SPDX-License-Identifier: MIT
#include "moe_cache/simulation.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

int main() {
    using namespace moe_cache;
    const auto trace = generate(Workload::zipf, {1, 256, 8, 3}, 4096, 17);
    const auto freq = histogram(trace, 512);
    std::cout << "policy,batches,ns_per_batch,ns_per_unique,checksum\n";
    for (const auto policy : policies) {
        LayerCache cache(256, {45, 195}, policy, freq.front());
        for (const auto& route : trace.routes) cache.access(route);
        Count checksum = 0, unique = 0;
        constexpr std::size_t passes = 32;
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < passes; ++i) {
            for (const auto& route : trace.routes) {
                const auto hits = cache.access(route);
                checksum += hits.vram + 7 * hits.ram + 29 * hits.nvme;
                unique += hits.unique();
            }
        }
        const auto ns = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - begin).count();
        const auto batches = trace.rounds() * passes;
        if (!cache.valid()) return 1;
        std::cout << name(policy) << ',' << batches << ',' << std::fixed << std::setprecision(2)
                  << ns / static_cast<double>(batches) << ',' << ns / static_cast<double>(unique)
                  << ',' << checksum << '\n';
    }
}
