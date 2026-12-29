// SPDX-License-Identifier: MIT
#include "sm86/moe.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace sm86 {
namespace {
constexpr auto max_size = std::numeric_limits<std::size_t>::max();

bool valid_counts(const ExpertLayout& e) noexcept {
    const auto total = std::uint64_t{e.n_core} + e.n_dynamic;
    return total != 0 && total <= (std::uint64_t{1} << 32);
}

bool valid_routes(const Problem& p) noexcept {
    return p.tokens >= 1 && p.tokens <= 8 && p.top_k >= 1 && p.top_k <= 65535 &&
           valid_counts(p.experts);
}

bool valid_slots(const Problem& p, std::span<const std::uint32_t> ids) noexcept {
    if (!valid_routes(p) || ids.size() != p.tokens * p.top_k) return false;
    const auto count = std::uint64_t{p.experts.n_core} + p.experts.n_dynamic;
    return std::all_of(ids.begin(), ids.end(), [count](auto id) { return id < count; });
}

// Padding after the last matrix need not be backed by storage.
template<class Block>
std::optional<std::size_t> pool_size(const Problem& p, std::uint32_t count,
                                     std::size_t stride) noexcept {
    if (count == 0) return 0;
    const auto blocks = std::uint64_t{p.rows} * (p.columns / QK_K);
    if (blocks > max_size / sizeof(Block)) return std::nullopt;
    const auto bytes = static_cast<std::size_t>(blocks) * sizeof(Block);
    if (stride < bytes || stride % alignof(Block) != 0 ||
        count - 1 > (max_size - bytes) / stride) return std::nullopt;
    return (count - 1) * stride + bytes;
}

template<class Block>
void run_tile(const std::byte* weights, const float* input, float* output,
              const Tile& tile, std::uint32_t columns) noexcept {
    const std::size_t blocks = columns / QK_K;
    for (auto row = tile.first_row; row < tile.first_row + tile.row_count; ++row) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            Block block;
            std::memcpy(&block, weights + (row * blocks + b) * sizeof(Block), sizeof(Block));
            std::array<float, QK_K> values;
            dequantize(block, values);
            for (unsigned i = 0; i < QK_K; ++i) sum += values[i] * input[b * QK_K + i];
        }
        output[row] = sum;
    }
}
} // namespace

std::optional<std::uint32_t> encode_slot(const ExpertLayout& e, Expert expert) noexcept {
    if (valid_counts(e)) {
        if (expert.format == Format::IQ2_XXS && expert.index < e.n_core) return expert.index;
        if (expert.format == Format::IQ1_S && expert.index < e.n_dynamic) return e.n_core + expert.index;
    }
    return std::nullopt;
}

std::optional<Expert> decode_slot(const ExpertLayout& e, std::uint32_t slot) noexcept {
    if (!valid_counts(e)) return std::nullopt;
    if (slot < e.n_core) return Expert{Format::IQ2_XXS, slot};
    if (slot - e.n_core < e.n_dynamic) return Expert{Format::IQ1_S, slot - e.n_core};
    return std::nullopt;
}

bool DualSlotTable::in_bounds(std::uint32_t token, std::uint32_t rank) const noexcept {
    return valid_routes(problem_) && ids_.size() == problem_.tokens * problem_.top_k &&
           token < problem_.tokens && rank < problem_.top_k;
}

bool DualSlotTable::set(std::uint32_t token, std::uint32_t rank, Expert expert) noexcept {
    auto slot = encode_slot(problem_.experts, expert);
    return slot && set_slot(token, rank, *slot);
}

bool DualSlotTable::set_slot(std::uint32_t token, std::uint32_t rank, std::uint32_t slot) noexcept {
    if (!in_bounds(token, rank) || !decode_slot(problem_.experts, slot)) return false;
    ids_[token * problem_.top_k + rank] = slot;
    return true;
}

std::optional<std::uint32_t> DualSlotTable::get(std::uint32_t token, std::uint32_t rank) const noexcept {
    if (!in_bounds(token, rank)) return std::nullopt;
    const auto slot = ids_[token * problem_.top_k + rank];
    if (decode_slot(problem_.experts, slot)) return slot;
    return std::nullopt;
}

bool DualSlotTable::valid() const noexcept { return valid_slots(problem_, ids_); }

std::optional<Tile> TilePlan::tile(std::uint32_t x, std::uint32_t rank,
                                   std::uint32_t token) const noexcept {
    if (x >= tiles_per_route || rank >= ranks || token >= tokens) return std::nullopt;
    const auto first = x * rows_per_cta;
    return Tile{token * ranks + rank, first, std::min(rows_per_cta, rows - first)};
}

std::optional<TilePlan> plan_tiles(const Problem& p) noexcept {
    const auto& e = p.experts;
    if (!valid_routes(p) || p.rows == 0 || p.columns == 0 || p.columns % QK_K ||
        std::uint64_t{p.tokens} * p.columns > max_size / sizeof(float) ||
        std::uint64_t{p.tokens} * p.top_k * p.rows > max_size / sizeof(float) ||
        !pool_size<BlockIQ2XXS>(p, e.n_core, e.core_expert_stride) ||
        !pool_size<BlockIQ1S>(p, e.n_dynamic, e.dyn_expert_stride)) return std::nullopt;
    return TilePlan{1 + (p.rows - 1) / rows_per_cta, p.top_k, p.tokens, p.rows};
}

bool gemv(const Problem& p, const HostBuffers& b) noexcept {
    const auto plan = plan_tiles(p);
    const auto& e = p.experts;
    if (!plan || !valid_slots(p, b.slots) ||
        b.input.size() < std::size_t{p.tokens} * p.columns ||
        b.output.size() < std::size_t{p.tokens} * p.top_k * p.rows ||
        b.core.size() < *pool_size<BlockIQ2XXS>(p, e.n_core, e.core_expert_stride) ||
        b.dynamic.size() < *pool_size<BlockIQ1S>(p, e.n_dynamic, e.dyn_expert_stride)) return false;

    for (std::uint32_t t = 0; t < p.tokens; ++t) {
        const float* input = b.input.data() + std::size_t{t} * p.columns;
        for (std::uint32_t k = 0; k < p.top_k; ++k) {
            for (std::uint32_t x = 0; x < plan->tiles_per_route; ++x) {
                const auto tile = *plan->tile(x, k, t);
                const auto slot = b.slots[tile.route];
                float* output = b.output.data() + std::size_t{tile.route} * p.rows;
                if (slot < e.n_core) {
                    run_tile<BlockIQ2XXS>(b.core.data() + slot * e.core_expert_stride,
                                          input, output, tile, p.columns);
                } else {
                    run_tile<BlockIQ1S>(b.dynamic.data() + (slot - e.n_core) * e.dyn_expert_stride,
                                        input, output, tile, p.columns);
                }
            }
        }
    }
    return true;
}
} // namespace sm86
