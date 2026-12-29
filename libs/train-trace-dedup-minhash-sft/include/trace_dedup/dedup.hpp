#pragma once

#include "trace_dedup/content.hpp"
#include "trace_dedup/minhash.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace trace_dedup {

struct Trace {
    std::string_view id;
    std::string_view text;
    double score = 0;
    std::string_view project{};
    std::string_view prompt{};
};

struct Config {
    Shingling shingling{};
    Comments comments = Comments::mixed;
    double threshold = 0.80;
    std::size_t bands = 32;
    std::size_t rows = 4;
    std::uint64_t seed = MinHasher::default_seed;
};

enum class Source { lsh, prefix };

struct Match {
    std::size_t left;
    std::size_t right;
    double similarity;
    Source source;
};

// Called once per qualifying pair of distinct exact representatives.
using MatchObserver = std::function<void(const Match&)>;

struct Statistics {
    std::size_t exact_duplicates{};
    std::size_t clusters{};
    std::size_t lsh_candidates{};
    std::size_t lsh_matches{};
    std::size_t prefix_candidates{};
    std::size_t prefix_matches{};
    // Time indexing, probing and verifying LSH candidates, excluding signature creation.
    std::chrono::nanoseconds lsh_time{};
};

struct Detection {
    // Each entry is an input index. Highest score wins, then lexicographically first id.
    std::vector<std::size_t> exact_of;
    std::vector<std::size_t> cluster_of;
    Statistics stats;
};

class Deduplicator {
public:
    explicit Deduplicator(Config config = {});
    [[nodiscard]] Detection detect(std::span<const Trace> traces,
                                   const MatchObserver& observe = {}) const;

private:
    Config config_;
    MinHasher hasher_;
};

} // namespace trace_dedup
