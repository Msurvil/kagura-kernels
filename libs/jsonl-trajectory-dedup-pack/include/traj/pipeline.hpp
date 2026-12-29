#pragma once

#include "traj/dedup.hpp"
#include "traj/shard.hpp"

namespace traj {

struct Stats {
    std::uint64_t bytes{}, lines{}, written{}, malformed{}, incomplete{}, failed{},
        too_short{}, oversized{}, exact{}, near{}, replacements{}, clamped{};
};

// Consumes the stream and finalizes the shard. Throws on I/O errors.
Stats pack(std::istream& input, ShardWriter& writer, const Redactor& redactor,
           const Limits& limits = {}, DedupConfig config = {});

} // namespace traj
