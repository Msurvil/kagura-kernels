#pragma once

#include "longctx/scoring.hpp"

#include <cstdint>
#include <vector>

namespace longctx {

using BlockId = std::uint32_t;

struct BlockSummary {
    std::size_t tokens;
    std::span<const float> centroid;
    std::span<const float> minimum;
    std::span<const float> maximum;
};

// Reuse one workspace per reader. Results last until its next ranking.
class QueryWorkspace {
public:
    explicit QueryWorkspace(std::size_t max_blocks);
    std::span<const BlockId> rank(std::span<const float> scores, std::size_t budget);

private:
    friend class SparseBlockIndex;
    std::vector<float> scores_;
    std::vector<BlockId> ids_, buffer_;
};

class SparseBlockIndex {
public:
    SparseBlockIndex(std::size_t dimension, std::size_t max_tokens);

    std::size_t dimension() const noexcept { return dimension_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t blocks() const noexcept { return block_count(size_); }
    std::size_t capacity() const noexcept { return capacity_; }

    void clear() noexcept { size_ = 0; }
    void append(std::span<const float> keys);
    BlockSummary block(std::size_t id) const;

    void score(std::span<const float> query, std::span<float> scores,
               Backend backend = Backend::automatic) const;
    std::span<const BlockId> select(std::span<const float> query, std::size_t budget,
                                    QueryWorkspace& workspace,
                                    Backend backend = Backend::automatic) const;

private:
    std::size_t dimension_, capacity_, size_ = 0;
    std::vector<float> centroids_, minima_, maxima_;
    std::vector<double> partial_sum_;
};

} // namespace longctx
