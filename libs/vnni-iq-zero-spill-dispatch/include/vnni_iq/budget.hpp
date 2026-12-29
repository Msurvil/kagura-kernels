#pragma once

#include <array>
#include <cstddef>

namespace vnni_iq {

enum class Format { iq1_5, iq2, iq3 };
enum class Backend { automatic, scalar, avx2, avx_vnni };

inline constexpr std::array formats{Format::iq1_5, Format::iq2, Format::iq3};
inline constexpr std::array row_unrolls{1u, 2u, 4u};
inline constexpr std::array token_tiles{1u, 2u, 4u, 5u, 8u};

constexpr bool valid_format(Format f) noexcept {
    return f == Format::iq1_5 || f == Format::iq2 || f == Format::iq3;
}

struct YmmRegisterBudgetModel {
    static constexpr unsigned physical = 16;
    static constexpr unsigned limit = physical - 1;
    unsigned accum;
    unsigned lut_unpack;
    unsigned act_cache;
    unsigned scratch;

    constexpr unsigned live() const noexcept {
        return accum + lut_unpack + act_cache + scratch;
    }
    constexpr bool fits() const noexcept { return live() <= limit; }

    // The decoded vector shares its slot with the in-progress index.
    // IQ2 uses a memory mask, IQ3 keeps the common mask, IQ1.5 keeps two LUTs.
    static constexpr YmmRegisterBudgetModel count(Format f, unsigned rows,
                                                  unsigned tokens) noexcept {
        if (!valid_format(f) || rows == 0 || rows > 4 || tokens == 0 || tokens > 8)
            return {physical + 1, 0, 0, 0};
        return {rows * tokens, f == Format::iq2 ? 2u : 3u, tokens, 2};
    }

    static constexpr bool accepts(Format f, unsigned rows, unsigned tokens) noexcept {
        return (rows == 1 || rows == 2 || rows == 4) &&
               (tokens == 1 || tokens == 2 || tokens == 4 || tokens == 5 || tokens == 8) &&
               count(f, rows, tokens).fits();
    }
};

struct Tile {
    unsigned row_unroll{};
    unsigned token_tile{};    // Public specialization
    unsigned active_tokens{}; // A four-token kernel can have a three-token suffix
    unsigned live_ymms{};
};

// Minimize weight passes. Avoid a singleton suffix when two tokens can
// share the last pass, then maximize decode reuse and activation reuse.
constexpr Tile next_tile(Format f, std::size_t remaining, std::size_t rows) noexcept {
    Tile best{};
    for (const unsigned capacity : token_tiles) {
        const unsigned active = remaining == 3 && capacity == 4 ? 3 : capacity;
        if (active > remaining || remaining - active == 1) continue;
        for (const unsigned r : row_unrolls) {
            if (r > rows || !YmmRegisterBudgetModel::accepts(f, r, capacity)) continue;
            if (active > best.active_tokens ||
                (active == best.active_tokens && r > best.row_unroll)) {
                best = {r, capacity, active, YmmRegisterBudgetModel::count(f, r, active).live()};
            }
        }
    }
    return best;
}

} // namespace vnni_iq
