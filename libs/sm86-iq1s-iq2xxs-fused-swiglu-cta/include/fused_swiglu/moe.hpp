// SPDX-License-Identifier: MIT
#pragma once

#include "fused_swiglu/codec.hpp"

#include <optional>
#include <type_traits>

namespace fused_swiglu {

inline constexpr int max_tokens = 8;
inline constexpr int token_tile = 4;
inline constexpr int tile_width = 2304;
inline constexpr int tile_elements = tile_width * token_tile;
static_assert(tile_width % block_size == 0);
static_assert(tile_elements * sizeof(float) <= 48 * 1024);

struct Shape {
    int h = 5120;
    int i = 2304;
    int m = 1;

    bool valid() const noexcept;
    std::size_t matrix_blocks() const noexcept { return std::size_t(h / block_size) * i; }
    std::size_t io_size() const noexcept { return std::size_t(m) * h; }
    std::size_t inter_size() const noexcept { return std::size_t(m) * i; }
};

enum class Format { iq2_xxs, iq1_s };

struct LruEntry {
    std::optional<std::size_t> expert;
    std::size_t rank = 0; // zero is most recently used
};

struct Placement {
    std::size_t slot;
    Format format;
    bool hit;
    std::optional<std::size_t> evicted;
};

// The first n_core expert IDs have fixed slots. The caller owns the LRU
// storage and loads weights on misses, before submitting any dependent plan.
class DualSlotTable {
public:
    DualSlotTable(std::size_t n_core, std::span<LruEntry> dynamic) noexcept;
    std::optional<Format> format(std::size_t slot) const noexcept;
    std::optional<Placement> acquire(std::size_t expert) noexcept;

private:
    std::size_t core_;
    std::span<LruEntry> dynamic_;
};

struct ExpertView {
    const void* w13; // [2 * I, H], all gate rows followed by all up rows
    const void* w2;  // [H, I]
    std::size_t w13_blocks;
    std::size_t w2_blocks;
    Format format;
};

template<class Block>
ExpertView bind(std::span<const Block> w13, std::span<const Block> w2) noexcept {
    static_assert(std::is_same_v<Block, BlockIQ2XXS> || std::is_same_v<Block, BlockIQ1S>);
    return {w13.data(), w2.data(), w13.size(), w2.size(),
            std::is_same_v<Block, BlockIQ2XXS> ? Format::iq2_xxs : Format::iq1_s};
}

// Trivially copyable for kernel parameters and graph capture. Views must
// remain resident at the same addresses for the lifetime of each submission.
struct Plan {
    Shape shape;
    ExpertView experts[max_tokens];
    bool valid() const noexcept;
};
static_assert(std::is_trivially_copyable_v<Plan>);

std::optional<Plan> make_plan(Shape shape, const DualSlotTable& table,
                              std::span<const ExpertView> slots,
                              std::span<const std::size_t> routes) noexcept;

using Input = std::span<const float>;
using Output = std::span<float>;

// All activations are row-major FP32. Caller buffers must be disjoint.
// The oracle decodes scalar weights independently of the block GEMVs.
bool reference(const Plan& plan, Input x, Output inter, Output y) noexcept;
bool gemv_w13_swiglu(const Plan& plan, Input x, Output inter) noexcept;
bool gemv_w2(const Plan& plan, Input inter, Output y) noexcept;
bool unfused(const Plan& plan, Input x, Output inter, Output y) noexcept;
bool fused(const Plan& plan, Input x, Output y) noexcept;

} // namespace fused_swiglu
