#include "longctx/index.hpp"
#include "checked.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace longctx {
namespace {

std::size_t checked_blocks(std::size_t count) {
    if (count > std::numeric_limits<BlockId>::max()) throw std::length_error("too many blocks");
    return count;
}

// Unsigned ascending order of these keys is float descending order.
// Canonicalizing both zeros preserves the block-ID tie break.
constexpr std::uint32_t order_key(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value == 0 ? 0.0f : value);
    return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

} // namespace

QueryWorkspace::QueryWorkspace(std::size_t max_blocks)
    : scores_(checked_blocks(max_blocks)), ids_(max_blocks), buffer_(max_blocks) {}

std::span<const BlockId> QueryWorkspace::rank(std::span<const float> scores, std::size_t budget) {
    const auto count = scores.size();
    if (count > ids_.size()) throw std::length_error("ranking workspace too short");
    if (budget == 0 || count == 0) return {};

    std::array<std::array<BlockId, 256>, 4> offsets{};
    for (float score : scores) {
        if (!std::isfinite(score)) throw std::domain_error("nonfinite score");
        const auto key = order_key(score);
        for (unsigned pass = 0; pass < 4; ++pass) ++offsets[pass][(key >> (8 * pass)) & 255];
    }

    std::iota(ids_.begin(), ids_.begin() + count, BlockId{0});
    for (unsigned pass = 0; pass < 4; ++pass) {
        auto& positions = offsets[pass];
        BlockId base = 0;
        for (auto& frequency : positions) {
            const auto next = base + frequency;
            frequency = base;
            base = next;
        }
        for (std::size_t i = 0; i < count; ++i) {
            const BlockId id = ids_[i];
            const auto digit = (order_key(scores[id]) >> (8 * pass)) & 255;
            buffer_[positions[digit]++] = id;
        }
        ids_.swap(buffer_);
    }
    return {ids_.data(), std::min(budget, count)};
}

SparseBlockIndex::SparseBlockIndex(std::size_t dimension, std::size_t max_tokens)
    : dimension_(detail::positive(dimension)), capacity_(max_tokens),
      centroids_(detail::product(checked_blocks(block_count(max_tokens)), dimension_)),
      minima_(centroids_.size()), maxima_(centroids_.size()), partial_sum_(dimension_) {}

void SparseBlockIndex::append(std::span<const float> keys) {
    if (keys.size() % dimension_) throw std::invalid_argument("incomplete key");
    if (keys.size() / dimension_ > capacity_ - size_) throw std::length_error("index full");
    for (float x : keys) {
        if (!std::isfinite(x)) throw std::domain_error("nonfinite key");
    }

    while (!keys.empty()) {
        const std::size_t offset = size_ % block_tokens;
        const std::size_t added = std::min(block_tokens - offset, keys.size() / dimension_);
        const std::size_t first = (size_ / block_tokens) * dimension_;
        auto* lo = minima_.data() + first;
        auto* hi = maxima_.data() + first;
        if (!offset) {
            std::fill(partial_sum_.begin(), partial_sum_.end(), 0.0);
            std::copy_n(keys.data(), dimension_, lo);
            std::copy_n(keys.data(), dimension_, hi);
        }
        for (std::size_t t = 0; t < added; ++t) {
            for (std::size_t d = 0; d < dimension_; ++d) {
                const float x = keys[t * dimension_ + d];
                partial_sum_[d] += x;
                lo[d] = std::min(lo[d], x);
                hi[d] = std::max(hi[d], x);
            }
        }
        for (std::size_t d = 0; d < dimension_; ++d) {
            centroids_[first + d] = static_cast<float>(partial_sum_[d] / (offset + added));
        }
        size_ += added;
        keys = keys.subspan(added * dimension_);
    }
}

BlockSummary SparseBlockIndex::block(std::size_t id) const {
    if (id >= blocks()) throw std::out_of_range("missing block");
    const auto first = id * dimension_;
    return {std::min(block_tokens, size_ - id * block_tokens),
            {centroids_.data() + first, dimension_},
            {minima_.data() + first, dimension_},
            {maxima_.data() + first, dimension_}};
}

void SparseBlockIndex::score(std::span<const float> query, std::span<float> scores,
                             Backend backend) const {
    if (query.size() != dimension_ || scores.size() != blocks()) {
        throw std::invalid_argument("incorrect query or score length");
    }
    for (float x : query) {
        if (!std::isfinite(x)) throw std::domain_error("nonfinite query");
    }
    score_rows(query, {centroids_.data(), blocks() * dimension_}, scores, backend);
}

std::span<const BlockId> SparseBlockIndex::select(std::span<const float> query, std::size_t budget,
                                                  QueryWorkspace& workspace, Backend backend) const {
    if (workspace.scores_.size() < blocks()) throw std::length_error("query workspace too short");
    std::span<float> scores(workspace.scores_.data(), blocks());
    score(query, scores, backend);
    return workspace.rank(scores, budget);
}

} // namespace longctx
