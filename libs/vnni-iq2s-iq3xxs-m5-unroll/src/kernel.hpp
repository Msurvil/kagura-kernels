#pragma once

#include <vnni_iq/gemv.hpp>

#include <bit>
#include <limits>
#include <type_traits>
#include <utility>

namespace vnni_iq::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

constexpr float from_half(std::uint16_t h) noexcept {
    const unsigned exponent = (h >> 10) & 31u;
    const std::uint32_t fraction = h & 1023u;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return (h & 0x8000u) ? -value : value;
    }
    const std::uint32_t e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(((h & 0x8000u) << 16) | (e << 23) | (fraction << 13));
}

static_assert(from_half(0xbc00) == -1.0f && from_half(1) == 0x1p-24f);

template<class W>
inline constexpr float scale_unit = std::is_same_v<W, iq2_s> ? 0.125f : 0.25f;

constexpr std::uint32_t metadata(const iq3_xxs& w, unsigned group) noexcept {
    const auto* p = w.qs + 64 + 4 * group;
    return p[0] | (p[1] << 8) | (p[2] << 16) | (std::uint32_t{p[3]} << 24);
}

// A fold instantiates the body for each column, including in unoptimized builds.
template<std::size_t M, class F>
inline void columns(F&& body) noexcept {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (body(std::integral_constant<std::size_t, I>{}), ...);
    }(std::make_index_sequence<M>{});
}

template<class F>
void select_width(std::size_t m, F&& run) noexcept {
    switch (m) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
    }
}

template<class W>
struct problem {
    const W* weights;
    const q8_k* x;
    float* out;
    std::size_t rows;
    std::size_t blocks;
};

template<class W, class F>
void run_tiles(problem<W> p, options opts, F tile) noexcept {
    select_width(opts.m, [&]<std::size_t M>() {
        std::size_t row = 0;
        if (opts.tile == row_tile::two) {
            for (; row + 1 < p.rows; row += 2) tile.template operator()<M, 2>(p, row);
        }
        for (; row < p.rows; ++row) tile.template operator()<M, 1>(p, row);
    });
}

template<class W> void scalar(problem<W>, options) noexcept;
template<class W> void avx2(problem<W>, options) noexcept;
template<class W> void avx_vnni(problem<W>, options) noexcept;

} // namespace vnni_iq::detail
