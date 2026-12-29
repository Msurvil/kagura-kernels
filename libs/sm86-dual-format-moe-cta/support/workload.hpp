// SPDX-License-Identifier: MIT
#pragma once
#include "sm86/moe.hpp"
#include <vector>

namespace workload {
using namespace sm86;

enum class Pattern { core, dynamic, mixed, reversed };
inline constexpr Pattern patterns[] = {Pattern::core, Pattern::dynamic, Pattern::mixed};
inline constexpr unsigned batches[] = {1, 4, 5, 8};

// Generate valid wire bytes directly, independently of either quantizer.
// Powers of two and small integer inputs make the parity fixtures exact.
struct Data {
    Problem p;
    std::vector<std::byte> core, dynamic;
    std::vector<float> input;
    std::vector<std::uint32_t> slots;
    std::vector<float> output;

    explicit Data(unsigned tokens, unsigned rows = 7, unsigned columns = 512, unsigned top_k = 4)
        : p{tokens, top_k, rows, columns,
            {3, 3, std::size_t{rows} * (columns / QK_K) * sizeof(BlockIQ2XXS) + 10,
                   std::size_t{rows} * (columns / QK_K) * sizeof(BlockIQ1S) + 14}},
          core(p.experts.n_core * p.experts.core_expert_stride),
          dynamic(p.experts.n_dynamic * p.experts.dyn_expert_stride),
          input(std::size_t{tokens} * columns), slots(tokens * top_k),
          output(slots.size() * rows) {
        std::uint32_t state = 0x7b7d431u;
        auto next = [&state] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        auto fill = [&](auto& pool, std::size_t stride, std::size_t bytes) {
            for (std::size_t offset = 0; offset < pool.size(); offset += stride) {
                for (std::size_t i = 0; i < std::size_t{rows} * (columns / QK_K); ++i) {
                    auto* q = pool.data() + offset + i * bytes;
                    q[0] = std::byte{0};
                    q[1] = static_cast<std::byte>(0x20 + 4 * (next() & 3));
                    for (std::size_t j = 2; j < bytes; ++j) q[j] = static_cast<std::byte>(next() & 255);
                }
            }
        };
        fill(core, p.experts.core_expert_stride, sizeof(BlockIQ2XXS));
        fill(dynamic, p.experts.dyn_expert_stride, sizeof(BlockIQ1S));
        for (auto& x : input) x = static_cast<float>(static_cast<int>(next() % 17) - 8) / 16;
        route(Pattern::mixed);
    }

    void route(Pattern pattern) {
        for (unsigned i = 0; i < slots.size(); ++i) {
            const bool is_core = pattern == Pattern::core ||
                (pattern == Pattern::mixed && i % 2 == 0) || (pattern == Pattern::reversed && i % 2);
            slots[i] = is_core ? i % p.experts.n_core :
                                 p.experts.n_core + i % p.experts.n_dynamic;
        }
    }

    HostBuffers buffers() noexcept { return {core, dynamic, input, slots, output}; }
};
} // namespace workload
