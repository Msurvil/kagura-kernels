#pragma once

#include "budget.hpp"
#include <cstdint>
#include <span>

namespace vnni_iq {

enum class Status { ok, invalid_shape, short_buffer, invalid_index, unsupported_backend, invalid_tile };

constexpr unsigned block_columns(Format f) noexcept {
    return f == Format::iq1_5 ? 512 : f == Format::iq2 ? 128 : 256;
}
constexpr unsigned block_bytes(Format f) noexcept {
    return f == Format::iq2 ? 32 : 96;
}

struct Layout {
    std::size_t indices_per_row;
    std::size_t bytes_per_row;
};

constexpr std::size_t max_columns = 2147483647u / (255u * 11u);

constexpr Layout layout(Format f, std::size_t columns) noexcept {
    if (!valid_format(f) || columns > max_columns) return {};
    const auto length = block_columns(f);
    const auto pairs = columns / 64 * 32 + (columns % 64 < 32 ? columns % 64 : 32);
    return {f == Format::iq1_5 ? pairs : columns,
            (columns + length - 1) / length * block_bytes(f)};
}

// Indices are in logical order. IQ1.5 pairs positions 32 apart within each
// 64-column group. A final partial group lists only pairs with a first member.
Status pack(Format f, std::size_t rows, std::size_t columns,
            std::span<const std::uint8_t> indices, std::span<std::uint8_t> packed) noexcept;

struct Problem {
    std::size_t rows;
    std::size_t tokens;
    std::size_t columns;
    std::span<const std::uint8_t> packed;       // rows x bytes_per_row
    std::span<const std::uint8_t> activations;  // tokens x columns
    std::span<std::int32_t> output;             // rows x tokens
};

Backend best_backend() noexcept;
bool available(Backend backend) noexcept;
Status gemv(Format f, const Problem& p, Backend backend = Backend::automatic) noexcept;

namespace detail {
Status fixed(Format f, const Problem& p, Backend backend, unsigned rows, unsigned tokens) noexcept;
}

template<Format F, unsigned RowUnroll, unsigned TokenTile>
struct MicroKernel {
    static_assert(YmmRegisterBudgetModel::accepts(F, RowUnroll, TokenTile),
                  "invalid or over-budget VEX kernel");
    static constexpr auto budget = YmmRegisterBudgetModel::count(F, RowUnroll, TokenTile);

    static Status run(const Problem& p, Backend backend = Backend::automatic) noexcept {
        return detail::fixed(F, p, backend, RowUnroll, TokenTile);
    }
};

} // namespace vnni_iq
