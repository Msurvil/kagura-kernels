// SPDX-License-Identifier: MIT
#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mxfp4 {
namespace {

bool valid_tokens(std::size_t m) noexcept {
    return m >= 1 && m <= max_tokens;
}

bool valid_rows(Rows r) noexcept {
    return r == Rows::one || r == Rows::two;
}

// Use division for capacity checks so even hostile dimensions cannot wrap.
bool fits(std::size_t size, std::size_t rows, std::size_t width) noexcept {
    return rows <= size / width;
}

void quantize_block(const float* x, std::size_t count, Q8& out) noexcept {
    float peak = 0;
    for (std::size_t k = 0; k < count; ++k) {
        if (!std::isfinite(x[k])) {
            out = {};
            out.scale = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        peak = std::max(peak, std::abs(x[k]));
    }
    if (peak == 0) {
        out = {};
        return;
    }
    out.scale = std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
    const float inverse = 1.0f / out.scale;
    if (count < block_size) std::fill_n(out.lanes, block_size, std::int8_t{0});
    for (std::size_t k = 0; k < count; ++k) {
        const float q = std::isfinite(inverse) ? x[k] * inverse : x[k] / out.scale;
        const int rounded = static_cast<int>(q + std::copysign(0.5f, q));
        out.lanes[(k & 1) * 16 + k / 2] = static_cast<std::int8_t>(std::clamp(rounded, -127, 127));
    }
}

void quantize_tokens(std::size_t width, std::size_t tokens, const float* input, Q8* out) noexcept {
    for (std::size_t b = 0; b < blocks(width); ++b) {
        const std::size_t first = b * block_size;
        const std::size_t count = std::min(block_size, width - first);
        for (std::size_t m = 0; m < tokens; ++m)
            quantize_block(input + m * width + first, count, out[b * tokens + m]);
    }
}

Status run_expert(Shape s, Expert w, std::span<const Q8> q, std::span<const float> x,
                  bool prequantized, std::span<Q8> scratch, std::span<float> out,
                  Options options) noexcept {
    const auto [h, i, m] = s;
    if (!h || !i || !valid_tokens(m) || !valid_rows(options.rows))
        return Status::invalid_argument;
    const auto bh = blocks(h);
    const auto bi = blocks(i);
    const auto extra = prequantized ? 0 : bh * m;
    if (!fits(w.gate.size(), i, bh) || !fits(w.up.size(), i, bh) ||
        !fits(w.down.size(), h, bi) || !fits(out.size(), m, h) ||
        (prequantized ? q.size() < bh * m : !fits(x.size(), m, h)) ||
        scratch.size() < extra + bi * m) return Status::short_buffer;
    const auto kernel = detail::resolve(options.backend);
    if (!kernel) return Status::unsupported_backend;
    if (!prequantized) {
        quantize_tokens(h, m, x.data(), scratch.data());
        q = scratch.first(extra);
        scratch = scratch.subspan(extra);
    }

    alignas(32) float tile[max_tokens * block_size];
    for (std::size_t b = 0; b < bi; ++b) {
        const auto first = b * block_size;
        const auto count = std::min(block_size, i - first);
        kernel({w.gate.data() + first * bh, w.up.data() + first * bh, q.data(),
                tile, count, bh, block_size, m, options.rows});
        for (std::size_t t = 0; t < m; ++t)
            quantize_block(tile + t * block_size, count, scratch[b * m + t]);
    }
    kernel({w.down.data(), nullptr, scratch.data(), out.data(), h, bi, h, m, options.rows});
    return Status::ok;
}
} // namespace

Status quantize(std::size_t width, std::size_t tokens, std::span<const float> input,
                std::span<Q8> output) noexcept {
    if (!width || !valid_tokens(tokens)) return Status::invalid_argument;
    if (!fits(input.size(), tokens, width) || output.size() < blocks(width) * tokens)
        return Status::short_buffer;
    quantize_tokens(width, tokens, input.data(), output.data());
    return Status::ok;
}

Status project(std::size_t rows, std::size_t width, std::size_t tokens,
               std::span<const Block> weights, std::span<const Q8> input,
               std::span<float> output, Options options) noexcept {
    if (!rows || !width || !valid_tokens(tokens) || !valid_rows(options.rows))
        return Status::invalid_argument;
    const auto n = blocks(width);
    if (!fits(weights.size(), rows, n) || input.size() < n * tokens ||
        !fits(output.size(), tokens, rows)) return Status::short_buffer;
    const auto kernel = detail::resolve(options.backend);
    if (!kernel) return Status::unsupported_backend;
    kernel({weights.data(), nullptr, input.data(), output.data(), rows, n, rows, tokens,
            options.rows});
    return Status::ok;
}

Status fused_q8(Shape s, Expert w, std::span<const Q8> input, std::span<Q8> scratch,
                std::span<float> output, Options options) noexcept {
    return run_expert(s, w, input, {}, true, scratch, output, options);
}

Status fused(Shape s, Expert w, std::span<const float> input, std::span<Q8> scratch,
             std::span<float> output, Options options) noexcept {
    return run_expert(s, w, {}, input, false, scratch, output, options);
}
} // namespace mxfp4
