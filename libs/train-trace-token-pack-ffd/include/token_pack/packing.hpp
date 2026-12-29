#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace token_pack {

inline constexpr std::uint32_t max_context = 32768;

enum class Algorithm { FirstFitDecreasing, BestFitDecreasing, NextFit };
enum class Oversize { truncate, split_stride, drop };

struct Options {
    std::uint32_t max_seq_len = 8192;
    Algorithm algorithm = Algorithm::FirstFitDecreasing;
    Oversize oversize = Oversize::split_stride;
    // Disjoint chunks for oversized inputs only. Zero selects max_seq_len.
    std::uint32_t stride = 0;
};

struct Example {
    std::span<const std::int32_t> input_ids;
    std::span<const std::uint8_t> loss_mask;
};

struct Segment {
    std::uint32_t source_index;
    std::uint32_t source_offset;
    std::uint32_t length;
    std::uint32_t source_length;
    bool operator==(const Segment&) const = default;
};

struct Statistics {
    std::uint32_t example_count = 0;
    std::uint32_t split_examples = 0;
    std::uint32_t truncated_examples = 0;
    std::uint32_t dropped_examples = 0;
    std::uint64_t input_tokens = 0;
    std::uint64_t useful_tokens = 0;
    std::uint64_t truncated_tokens = 0;
    std::uint64_t dropped_tokens = 0;
    std::uint64_t total_bin_tokens = 0;

    [[nodiscard]] double efficiency() const noexcept {
        return total_bin_tokens == 0 ? 0.0 :
            static_cast<double>(useful_tokens) / static_cast<double>(total_bin_tokens);
    }
    bool operator==(const Statistics&) const = default;
};

struct Tensors;

// Owns the current placement and reusable workspace, never the input tokens.
class Packer {
public:
    Packer() = default;
    Packer(const Packer&) = delete;
    Packer& operator=(const Packer&) = delete;

    // Optional. Preallocate for any algorithm, counting segments after splitting.
    void reserve(std::size_t max_segments);
    void pack(std::span<const Example> examples, Options options = {});
    void pack_lengths(std::span<const std::uint32_t> lengths, Options options = {});

    [[nodiscard]] const Statistics& stats() const noexcept { return stats_; }
    [[nodiscard]] std::size_t bin_count() const noexcept { return bins_.size(); }
    [[nodiscard]] std::size_t segment_count() const noexcept { return segments_.size(); }
    [[nodiscard]] std::uint32_t context() const noexcept { return context_; }
    // In packed order. Views expire on the next pack, pack_lengths or reserve.
    [[nodiscard]] std::span<const Segment> bin(std::size_t index) const;

    // Pass the original examples in source order, disjoint from out. Binary
    // mask values are checked here so planning only needs the lengths.
    void emit_bin(std::size_t index, std::span<const Example> examples,
                  Tensors& out, std::int32_t pad_id = 0) const;

private:
    struct Item {
        Segment segment;
        std::uint32_t bin;
    };
    struct Bin {
        std::uint32_t first = 0;
        std::uint32_t count = 0;
        std::uint32_t remaining = 0;
    };
    using FreeSpace = std::set<std::pair<std::uint32_t, std::uint32_t>>;

    template<class LengthAt>
    void plan(std::size_t count, LengthAt length_at, Options options);
    void first_fit();
    void best_fit();
    void next_fit();
    void assign(Item& item, std::uint32_t bin_index);
    void group_segments();

    Statistics stats_;
    std::uint32_t context_ = 0;
    std::vector<Bin> bins_;
    std::vector<Segment> segments_;
    std::vector<Item> items_;
    std::vector<std::uint32_t> tree_;
    FreeSpace by_space_;
    std::vector<FreeSpace::node_type> spare_nodes_;
};

} // namespace token_pack
