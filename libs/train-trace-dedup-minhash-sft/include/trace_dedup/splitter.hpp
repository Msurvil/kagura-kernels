#pragma once

#include "trace_dedup/dedup.hpp"

namespace trace_dedup {

enum class Partition { train, validation, test };

struct SplitOptions {
    std::uint32_t train = 90;
    std::uint32_t validation = 5;
    std::uint32_t test = 5;
    std::uint64_t seed = 0x652bed3374f71a8dULL;
};

struct SplitResult {
    Detection detection;
    std::vector<Partition> partition; // Includes all discarded members.
    std::vector<std::size_t> representatives; // Kept indices in ascending id order.
    std::size_t groups{};
};

class ClusterSplitter {
public:
    explicit ClusterSplitter(Config config = {}, SplitOptions options = {});
    [[nodiscard]] SplitResult split(std::span<const Trace> traces,
                                    const MatchObserver& observe = {}) const;

private:
    Deduplicator detector_;
    SplitOptions options_;
};

} // namespace trace_dedup
