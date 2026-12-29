#pragma once

#include "prefill/grouper.hpp"

namespace prefill::detail {

// Check the CSR directory separately so planning never has to visit every row.
inline bool valid_directory(const Buckets& b) noexcept {
    if (!b.shape.valid() || b.expert_offsets.size() != b.shape.experts + 1 ||
        b.expert_offsets.front() != 0 || b.expert_offsets.back() != b.shape.routes()) {
        return false;
    }
    std::size_t active = 0;
    for (std::size_t e = 0; e < b.shape.experts; ++e) {
        if (b.expert_offsets[e] > b.expert_offsets[e + 1]) {
            return false;
        }
        if (b.bucket_len(e) != 0) {
            if (active >= b.active_experts.size() || b.active_experts[active++] != e) {
                return false;
            }
        }
    }
    return active == b.active_experts.size();
}

} // namespace prefill::detail
