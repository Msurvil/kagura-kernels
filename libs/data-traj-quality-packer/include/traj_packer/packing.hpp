#pragma once

#include "traj_packer/quality.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace traj_packer {

struct Placement {
    std::size_t index;
    std::size_t bin;
    std::uint32_t offset;

    bool operator==(const Placement&) const = default;
};

// Reusable segment tree. The returned plan is in (bin, offset) order and
// remains valid until the next call to plan() or destruction of the planner.
class FfdPlanner {
public:
    FfdPlanner(std::uint32_t context, std::size_t capacity);
    [[nodiscard]] std::span<const Placement> plan(std::span<const std::uint32_t> lengths);

private:
    std::uint32_t context_;
    std::size_t capacity_;
    std::vector<std::uint32_t> tree_;
    std::vector<Placement> placements_;
};

struct Document {
    std::uint64_t id;
    std::uint64_t input_index; // zero-based, includes rejected records

    bool operator==(const Document&) const = default;
};

struct PackedBin {
    std::span<const Token> input_ids;
    std::span<const std::uint32_t> position_ids;
    std::span<const std::int32_t> doc_ids; // local index into documents, -1 on padding
    std::span<const std::uint8_t> loss_mask;
    std::span<const std::uint32_t> cu_seqlens;
    std::span<const Document> documents;

    [[nodiscard]] bool can_attend(std::size_t query, std::size_t key) const noexcept {
        return query < doc_ids.size() && key <= query && doc_ids[query] >= 0 &&
               doc_ids[query] == doc_ids[key];
    }
};

} // namespace traj_packer
