// SPDX-License-Identifier: MIT
#pragma once

#include <moe_load_balance_router/router.hpp>

#include <vector>

namespace support {

// Example caller-owned storage. Allocate once for the largest batch, then reuse.
struct Storage {
    std::vector<moe::Index> offsets, offered_load, packed_tokens, packed_routes;
    std::vector<float> packed_weights;
    std::vector<moe::Index> unpermute;
    std::vector<moe::Overflow> overflow;
    std::vector<moe::Index> send_counts, scratch;

    Storage(moe::Index n, moe::Index experts, moe::Index ranks)
        : offsets(experts + 1), offered_load(experts), packed_tokens(n), packed_routes(n),
          packed_weights(n), unpermute(n), overflow(n), send_counts(ranks * ranks),
          scratch(experts) {}

    moe::DispatchBuffers buffers() noexcept {
        return {offsets, offered_load, packed_tokens, packed_routes, packed_weights,
                unpermute, overflow, send_counts, scratch};
    }
};

} // namespace support
