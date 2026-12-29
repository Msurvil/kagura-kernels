#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace prefill {

enum class Score { upper, centroid };
enum class Backend { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

struct BlockSummary {
    std::vector<float> k_mean;
    std::vector<float> k_min;
    std::vector<float> k_max;
    double max_norm;
};

// One finite FP32 key per token. Only complete blocks are visible to readers.
class Selector {
public:
    Selector(std::size_t dimensions, std::size_t block_size, std::size_t max_tokens);

    [[nodiscard]] std::size_t dimensions() const noexcept { return dimensions_; }
    [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] std::size_t token_count() const noexcept { return tokens_; }
    [[nodiscard]] std::size_t block_count() const noexcept { return tokens_ / block_size_; }

    void append(std::span<const float> key);
    void clear() noexcept { tokens_ = 0; }

    // Returns an owning snapshot for inspection, outside the scoring path.
    [[nodiscard]] BlockSummary summary(std::size_t block_id) const;

    // Write the first block_count() elements of out. The written range must
    // be disjoint from query. The type of out sets the precision.
    void score_blocks(std::span<const float> query, std::span<double> out,
                      Score score = Score::upper, Backend backend = Backend::automatic) const;
    void score_blocks(std::span<const float> query, std::span<float> out,
                      Score score = Score::upper, Backend backend = Backend::automatic) const;

    // Block i is eligible when (i + 1) * block_size() <= query_pos.
    // Mandatory blocks do not consume the global budget. The sorted result
    // borrows storage from this object until the next selection or clear().
    [[nodiscard]] std::span<const std::size_t> select_blocks(
        std::size_t query_pos, std::span<const float> query, std::size_t top_k_global,
        std::size_t sink_blocks, std::size_t local_window_blocks,
        Score score = Score::upper, Backend backend = Backend::automatic);

private:
    template<class T>
    void score_range(std::span<const float> query, std::size_t first, std::span<T> out,
                     Score score, Backend backend) const;

    std::size_t dimensions_;
    std::size_t block_size_;
    std::size_t max_tokens_;
    std::size_t tokens_ = 0;

    std::vector<double> sum_;
    std::vector<float> pending_min_, pending_max_;
    double max_squared_norm_ = 0;

    std::vector<float> mean_, min_, max_;
    std::vector<double> max_norm_;
    std::vector<double> scores_;
    std::vector<std::size_t> ids_;
};

} // namespace prefill
