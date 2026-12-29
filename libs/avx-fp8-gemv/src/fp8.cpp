// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>

#if defined(AVX_FP8_X86) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace avx_fp8 {
namespace {

bool detect_avx2() noexcept {
#if defined(AVX_FP8_X86) && defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(AVX_FP8_X86)
    // The compiler CPU detector also checks OSXSAVE and XCR0.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool fits(std::size_t rows, std::size_t cols, std::size_t count) noexcept {
    return rows != 0 && cols != 0 && rows <= count / cols;
}

bool is_channel(const MatrixViewFP8& w) noexcept {
    return w.block_rows == 1 && w.block_cols == w.cols;
}

bool quantize(std::span<const float> source, const MatrixViewFP8& w,
              std::uint8_t* weights, float* scales) noexcept {
    if (!w.valid() || !fits(w.rows, w.cols, source.size())) return false;
    for (std::size_t row = 0; row < w.rows;) {
        const auto end_row = row + std::min(w.block_rows, w.rows - row);
        for (std::size_t col = 0; col < w.cols;) {
            const auto end_col = col + std::min(w.block_cols, w.cols - col);
            float peak = 0;
            for (auto r = row; r < end_row; ++r) {
                for (auto k = col; k < end_col; ++k) {
                    const float a = std::abs(source[r * w.cols + k]);
                    if (std::isfinite(a)) peak = std::max(peak, a);
                }
            }
            const float scale = peak == 0 ? 1.0f :
                std::max(peak / 448.0f, std::numeric_limits<float>::denorm_min());
            *scales++ = scale;
            for (auto r = row; r < end_row; ++r) {
                for (auto k = col; k < end_col; ++k) {
                    const auto index = r * w.cols + k;
                    weights[index] = encode_e4m3fn(source[index] / scale);
                }
            }
            col = end_col;
        }
        row = end_row;
    }
    return true;
}

void gemv_scalar(const MatrixViewFP8& w, const float* x, float* y, std::size_t m) noexcept {
    const auto stride = detail::ceil_div(w.cols, w.block_cols);
    for (std::size_t r = 0; r < w.rows; ++r) {
        const float* scales = w.scales.data() + (r / w.block_rows) * stride;
        const auto* row = w.weights.data() + r * w.cols;
        for (std::size_t b = 0; b < m; ++b) {
            const float* in = x + b * w.cols;
            // Independent partial sums limit rounding error on long rows.
            float lanes[8]{};
            float tail = 0;
            for (std::size_t block = 0; block < stride; ++block) {
                const float scale = scales[block];
                if (scale == 0) continue;
                const auto col = block * w.block_cols;
                const auto end = col + std::min(w.block_cols, w.cols - col);
                auto k = col;
                for (; k + 8 <= end; k += 8) {
                    for (unsigned j = 0; j < 8; ++j)
                        lanes[j] += (detail::lut.values[row[k + j]] * scale) * in[k + j];
                }
                for (; k < end; ++k)
                    tail += (detail::lut.values[row[k]] * scale) * in[k];
            }
            for (unsigned j = 0; j < 4; ++j) lanes[j] += lanes[j + 4];
            y[b * w.rows + r] = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]) + tail;
        }
    }
}

bool gemv(const MatrixViewFP8& w, std::span<const float> x, std::span<float> y,
          std::size_t m, Backend backend, bool channel) noexcept {
    if (!w.valid() || is_channel(w) != channel || m == 0 || m > 16 ||
        !fits(m, w.cols, x.size()) || !fits(m, w.rows, y.size()) ||
        !backend_available(backend)) return false;
#ifdef AVX_FP8_X86
    if (backend != Backend::Scalar && backend_available(Backend::AVX2)) {
        detail::gemv_avx2(w, x.data(), y.data(), m);
        return true;
    }
#endif
    gemv_scalar(w, x.data(), y.data(), m);
    return true;
}

} // namespace

bool backend_available(Backend backend) noexcept {
    static const bool avx2 = detect_avx2();
    return backend == Backend::Auto || backend == Backend::Scalar ||
           (backend == Backend::AVX2 && avx2);
}

bool MatrixViewFP8::valid() const noexcept {
    const bool square = (block_rows == 64 || block_rows == 128) && block_rows == block_cols;
    return (is_channel(*this) || square) && fits(rows, cols, weights.size()) &&
           fits(detail::ceil_div(rows, block_rows), detail::ceil_div(cols, block_cols),
                scales.size());
}

float decode_e4m3fn(std::uint8_t code) noexcept {
    return detail::lut.values[code];
}

std::uint8_t encode_e4m3fn(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 24) & 0x80u;
    const auto mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return static_cast<std::uint8_t>(sign | 0x7fu);
    if (mag >= 0x43e00000u) return static_cast<std::uint8_t>(sign | 0x7eu);
    if (mag < 0x3c800000u) {
        // Subnormal grid, including the tie at the first normal.
        const float scaled = std::bit_cast<float>(mag) * 512.0f;
        auto units = static_cast<unsigned>(scaled);
        const float rem = scaled - static_cast<float>(units);
        if (rem > 0.5f || (rem == 0.5f && (units & 1u))) ++units;
        return static_cast<std::uint8_t>(sign | units);
    }
    // Drop 20 significand bits with a tie correction, then rebias 127 -> 7.
    const auto rounded = (mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20;
    return static_cast<std::uint8_t>(sign | (rounded - (120u << 3)));
}

bool decode_e4m3fn(std::span<const std::uint8_t> codes, std::span<float> values,
                    Backend backend) noexcept {
    if (values.size() < codes.size() || !backend_available(backend)) return false;
#ifdef AVX_FP8_X86
    if (backend != Backend::Scalar && backend_available(Backend::AVX2)) {
        detail::decode_avx2(codes.data(), values.data(), codes.size());
        return true;
    }
#endif
    for (std::size_t i = 0; i < codes.size(); ++i) values[i] = decode_e4m3fn(codes[i]);
    return true;
}

bool quantize_per_channel(std::span<const float> source, std::size_t rows, std::size_t cols,
                          std::span<std::uint8_t> weights, std::span<float> scales) noexcept {
    return quantize(source, {rows, cols, 1, cols, weights, scales}, weights.data(), scales.data());
}

bool quantize_block_scaled(std::span<const float> source, std::size_t rows, std::size_t cols,
                           std::size_t block_size, std::span<std::uint8_t> weights,
                           std::span<float> scales) noexcept {
    if (block_size != 64 && block_size != 128) return false;
    return quantize(source, {rows, cols, block_size, block_size, weights, scales},
                    weights.data(), scales.data());
}

bool gemv_fp8_per_channel(const MatrixViewFP8& w, std::span<const float> x, std::span<float> y,
                          std::size_t m, Backend backend) noexcept {
    return gemv(w, x, y, m, backend, true);
}

bool gemv_fp8_block_scaled(const MatrixViewFP8& w, std::span<const float> x, std::span<float> y,
                           std::size_t m, Backend backend) noexcept {
    return gemv(w, x, y, m, backend, false);
}

} // namespace avx_fp8
