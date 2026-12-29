#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace prefill {

enum class Policy : std::uint8_t { Adaptive, Fixed16, Fixed32, Fixed64 };
enum class ExpertKind : std::uint8_t { Inactive, SmallGemv, TiledGemm, SplitTile };
enum class Status : std::uint8_t {
    Ok, InvalidLaneCount, InvalidPolicy, TooManyExperts, InsufficientStorage
};

struct Options {
    std::uint32_t lanes;
    std::uint32_t gemv_cutoff = 4;
    Policy policy = Policy::Adaptive;
};

// Offsets are local to one expert. The padding is included in padded_tokens.
struct Block {
    std::uint32_t expert_id;
    std::uint32_t token_start;
    std::uint32_t valid_tokens;
    std::uint32_t padded_tokens;

    bool operator==(const Block&) const = default;
};

// One contiguous dispatch. Each wave takes up to lanes consecutive blocks.
struct Batch {
    std::uint32_t tile_m = 0;  // Zero denotes unpadded GEMV.
    std::uint64_t first_block = 0;
    std::uint64_t block_count = 0;
    std::uint64_t first_wave = 0;
    std::uint64_t wave_count = 0;

    bool operator==(const Batch&) const = default;
};

struct Placement {
    std::uint64_t wave;
    std::uint32_t lane;

    bool operator==(const Placement&) const = default;
};

struct PackResult {
    Status status = Status::Ok;
    std::uint32_t lanes = 0;
    std::array<Batch, 4> batches{};  // 64, 32, 16, GEMV. Skip empty batches.
    std::uint64_t useful_tokens = 0;
    std::uint64_t padded_tokens = 0;
    std::uint64_t block_count = 0;
    std::uint64_t wave_count = 0;
    std::uint64_t makespan = 0;  // Sum of wave durations in padded token rows.

    [[nodiscard]] std::uint32_t launch_count() const noexcept;
    [[nodiscard]] double padding_waste() const noexcept;
    [[nodiscard]] double thread_group_utilization() const noexcept;
    [[nodiscard]] std::optional<Placement> placement(std::uint64_t block_index) const noexcept;

    bool operator==(const PackResult&) const = default;
};

class TileBinPacker {
public:
    explicit constexpr TileBinPacker(Options options) noexcept : options_(options) {}

    // Supply disjoint spans. On success the first block_count blocks and
    // counts.size() kinds are written. Errors leave both spans untouched.
    // With InsufficientStorage, block_count gives the exact required capacity.
    [[nodiscard]] PackResult pack(std::span<const std::uint32_t> counts,
                                  std::span<Block> blocks,
                                  std::span<ExpertKind> kinds) const noexcept;

private:
    Options options_;
};

}  // namespace prefill
