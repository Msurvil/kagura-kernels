#pragma once

#include "ragged/metadata.hpp"

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace ragged {
namespace detail {

enum class operation { copy8, copy16, copy32, encode_bf16, decode_bf16, encode_fp8, decode_fp8 };
enum class flow { pack, unpack, gather, scatter, last };
using kernel = void (*)(const void*, void*, std::size_t, float) noexcept;

template<class S, class D>
constexpr operation select_operation() {
    constexpr bool src_float = std::is_same_v<S, float>;
    constexpr bool dst_float = std::is_same_v<D, float>;
    static_assert(src_float || std::is_same_v<S, bf16> || std::is_same_v<S, fp8_e4m3>);
    static_assert(dst_float || std::is_same_v<D, bf16> || std::is_same_v<D, fp8_e4m3>);
    static_assert(src_float || dst_float || std::is_same_v<S, D>,
                  "Direct BF16/FP8 conversion is unsupported");
    if constexpr (std::is_same_v<S, D>) {
        return src_float ? operation::copy32 :
               std::is_same_v<S, bf16> ? operation::copy16 : operation::copy8;
    } else if constexpr (src_float) {
        return std::is_same_v<D, bf16> ? operation::encode_bf16 : operation::encode_fp8;
    } else {
        return std::is_same_v<S, bf16> ? operation::decode_bf16 : operation::decode_fp8;
    }
}

status prepare(flow mode, operation op, std::span<const index> cu, std::size_t width,
               std::size_t max_len, std::size_t inputs, std::size_t outputs,
               options opt, kernel& run) noexcept;

template<flow Mode, class S, class D, class Input, class Output>
status transfer(std::span<const index> cu, std::size_t width, std::size_t max_len,
                Input src, Output dst, options opt) noexcept {
    constexpr auto op = select_operation<S, D>();
    constexpr bool scalable = op == operation::encode_fp8 || op == operation::decode_fp8;
    kernel run{};
    const auto result = prepare(Mode, op, cu, width, max_len, src.size(), dst.size(), opt, run);
    if (result != status::ok) {
        return result;
    }

    const auto batch = cu.size() - 1;
    if constexpr (Mode == flow::gather || Mode == flow::scatter) {
        // Check every view before writing the first token.
        for (std::size_t b = 0; b < batch; ++b) {
            const auto n = static_cast<std::size_t>(cu[b + 1] - cu[b]);
            if constexpr (Mode == flow::gather) {
                if (src[b].size() / width < n) return status::buffer_too_short;
            } else {
                if (dst[b].size() / width < n) return status::buffer_too_short;
            }
        }
    }

    for (std::size_t b = 0; b < batch; ++b) {
        const auto first = static_cast<std::size_t>(cu[b]);
        const auto end = static_cast<std::size_t>(cu[b + 1]);
        if (first == end) {
            if constexpr (Mode == flow::last) {
                std::fill_n(dst.data() + b * width, width, D{});
            }
            continue;
        }

        const S* in;
        D* out;
        if constexpr (Mode == flow::pack) {
            in = src.data() + b * max_len * width;
            out = dst.data() + first * width;
        } else if constexpr (Mode == flow::gather) {
            in = src[b].data();
            out = dst.data() + first * width;
        } else if constexpr (Mode == flow::unpack) {
            in = src.data() + first * width;
            out = dst.data() + b * max_len * width;
        } else if constexpr (Mode == flow::scatter) {
            in = src.data() + first * width;
            out = dst[b].data();
        } else {
            in = src.data() + (end - 1) * width;
            out = dst.data() + b * width;
        }

        const auto start = Mode == flow::last ? end - 1 : first;
        if (scalable && !opt.row_scales.empty()) {
            for (auto t = start; t < end; ++t) {
                const auto offset = (t - start) * width;
                run(in + offset, out + offset, width, opt.row_scales[t]);
            }
        } else {
            // Contiguous sequences sharing one scale need just one kernel call.
            run(in, out, (end - start) * width, opt.scale);
        }
    }
    return status::ok;
}

} // namespace detail

// All spans are measured in elements. cu must contain exactly B+1 offsets.
// Storage written by a call must be disjoint from its inputs and other outputs.
template<class S, class D>
[[nodiscard]] status pack_padded(std::span<const index> cu, std::size_t width,
                                 std::size_t max_len, std::span<const S> padded,
                                 std::span<D> packed, options opt = {}) noexcept {
    return detail::transfer<detail::flow::pack, S, D>(cu, width, max_len, padded, packed, opt);
}

template<class S, class D>
[[nodiscard]] status pack_scattered(std::span<const index> cu, std::size_t width,
                                    std::span<const std::span<const S>> views,
                                    std::span<D> packed, options opt = {}) noexcept {
    return detail::transfer<detail::flow::gather, S, D>(cu, width, 0, views, packed, opt);
}

// Padding beyond the live rows is left untouched.
template<class S, class D>
[[nodiscard]] status unpack_padded(std::span<const index> cu, std::size_t width,
                                   std::size_t max_len, std::span<const S> packed,
                                   std::span<D> padded, options opt = {}) noexcept {
    return detail::transfer<detail::flow::unpack, S, D>(cu, width, max_len, packed, padded, opt);
}

template<class S, class D>
[[nodiscard]] status unpack_scattered(std::span<const index> cu, std::size_t width,
                                      std::span<const S> packed,
                                      std::span<const std::span<D>> views,
                                      options opt = {}) noexcept {
    return detail::transfer<detail::flow::scatter, S, D>(cu, width, 0, packed, views, opt);
}

// Output shape [B, width]. Empty requests produce an all-zero row.
template<class S, class D>
[[nodiscard]] status unpack_last(std::span<const index> cu, std::size_t width,
                                 std::span<const S> packed, std::span<D> last,
                                 options opt = {}) noexcept {
    return detail::transfer<detail::flow::last, S, D>(cu, width, 0, packed, last, opt);
}

} // namespace ragged
