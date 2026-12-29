// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kv_sink_evictor {

using Position = std::uint64_t;

enum class Mode { token, page_max, page_mean };

struct Config {
    std::size_t sink_tokens = 0;
    std::size_t heavy_hitter_budget = 0;
    std::size_t recent_window = 0;
    double decay = 1.0;
    Mode mode = Mode::token;
    std::size_t page_size = 1; // 1 for tokens, 16 or 32 for pages
};

enum class Status {
    ok,
    plan_pending,
    no_pending_update,
    invalid_size,
    invalid_weight,
    position_overflow,
    target_too_small,
    output_too_small
};

struct Plan {
    Status status;
    std::size_t evicted_count = 0;
    std::size_t kept_count = 0;
};

// Optional synchronous callbacks. All offsets and lengths are in tokens.
// move must handle overlapping ranges like memmove. Neither callback may
// re-enter the evictor. truncate releases the unused tail after the moves.
struct CompactionHooks {
    void* context = nullptr;
    void (*move)(void* context, std::size_t src, std::size_t dst,
                 std::size_t length) noexcept = nullptr;
    void (*truncate)(void* context, std::size_t old_size, std::size_t new_size) noexcept = nullptr;
};

class Evictor {
public:
    // Allocates all storage here. Throws std::invalid_argument for invalid settings.
    explicit Evictor(Config config);

    [[nodiscard]] std::size_t budget() const noexcept { return positions_.size(); }
    [[nodiscard]] std::size_t kept_count() const noexcept { return kept_; }
    [[nodiscard]] Position next_position() const noexcept { return next_; }
    [[nodiscard]] std::span<const Position> positions() const noexcept {
        return {positions_.data(), kept_};
    }
    [[nodiscard]] std::span<const double> scores() const noexcept {
        return {scores_.data(), kept_};
    }

    // One weight per committed slot, followed by weights for 0..budget() new
    // consecutive tokens. Views above stay unchanged until a successful plan.
    [[nodiscard]] Status ingest_attention_scores(std::span<const float> attn_weights) noexcept;

    // Commit the staged update, retaining at most min(target_keep_count, budget()).
    // Supply disjoint buffers for ascending pre-compaction slot indices and
    // original token positions. Only the returned prefixes are written.
    // A failed plan preserves any pending update for retry and runs no hooks.
    [[nodiscard]] Plan plan_eviction(std::size_t target_keep_count,
                                     std::span<std::size_t> out_evicted_indices,
                                     std::span<Position> out_kept_positions,
                                     CompactionHooks hooks = {}) noexcept;

    [[nodiscard]] bool verify_invariants() const noexcept;
    void cancel_update() noexcept { pending_ = false; }
    void reset() noexcept;

private:
    struct Rank {
        double score;
        std::size_t offset;
        bool operator<(const Rank& other) const noexcept {
            return score < other.score || (score == other.score && offset < other.offset);
        }
    };

    [[nodiscard]] double unit_score(std::size_t offset) const noexcept;
    void select_evictions(std::size_t first, std::size_t last,
                          std::span<std::size_t> evicted) noexcept;

    Config config_;
    std::vector<Position> positions_;
    std::vector<double> scores_;
    std::vector<double> staged_;
    std::vector<Rank> heap_;
    Position next_ = 0;
    std::size_t kept_ = 0;
    std::size_t staged_count_ = 0;
    bool pending_ = false;
};

} // namespace kv_sink_evictor
