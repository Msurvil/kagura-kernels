// SPDX-License-Identifier: MIT
#pragma once
#include "blocks.hpp"
#include <optional>

namespace sm86 {
enum class Format : std::uint8_t { IQ2_XXS, IQ1_S };

struct ExpertLayout {
    std::uint32_t n_core, n_dynamic;
    std::size_t core_expert_stride, dyn_expert_stride; // bytes, including any padding
};
struct Problem {
    std::uint32_t tokens, top_k, rows, columns;
    ExpertLayout experts;
};

struct Expert {
    Format format;
    std::uint32_t index; // relative to this pool
};

std::optional<std::uint32_t> encode_slot(const ExpertLayout&, Expert) noexcept;
std::optional<Expert> decode_slot(const ExpertLayout&, std::uint32_t slot) noexcept;

// Non-owning, row-major table. Construction never modifies the caller's storage.
class DualSlotTable {
public:
    DualSlotTable(const Problem& problem, std::span<std::uint32_t> ids) noexcept
        : problem_(problem), ids_(ids) {}
    bool set(std::uint32_t token, std::uint32_t rank, Expert expert) noexcept;
    bool set_slot(std::uint32_t token, std::uint32_t rank, std::uint32_t slot) noexcept;
    std::optional<std::uint32_t> get(std::uint32_t token, std::uint32_t rank) const noexcept;
    bool valid() const noexcept;
    std::span<const std::uint32_t> slots() const noexcept { return ids_; }
private:
    bool in_bounds(std::uint32_t token, std::uint32_t rank) const noexcept;
    Problem problem_;
    std::span<std::uint32_t> ids_;
};

inline constexpr unsigned rows_per_cta = 4;
inline constexpr unsigned threads_per_cta = 32 * rows_per_cta;

struct Tile {
    std::uint32_t route, first_row, row_count;
};
struct TilePlan {
    std::uint32_t tiles_per_route, ranks, tokens, rows; // first three are grid.x, y, z
    std::optional<Tile> tile(std::uint32_t x, std::uint32_t rank, std::uint32_t token) const noexcept;
};
// Validates dimensions, CUDA grid limits, byte strides and address arithmetic.
std::optional<TilePlan> plan_tiles(const Problem&) noexcept;

struct HostBuffers {
    std::span<const std::byte> core, dynamic;
    std::span<const float> input;            // [tokens, columns]
    std::span<const std::uint32_t> slots;    // [tokens, top_k]
    std::span<float> output;                 // [tokens, top_k, rows]
};
// Output must not overlap any other buffer. Invalid metadata/slots leave it untouched.
bool gemv(const Problem& problem, const HostBuffers& buffers) noexcept;
} // namespace sm86
