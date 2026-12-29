#include "internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace avx_iq2xs {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

float fp16_to_fp32(std::uint16_t bits) noexcept {
    return detail::half_value(bits);
}

std::uint16_t fp32_to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const auto exp = (bits >> 23) & 255u;
    const auto frac = bits & 0x7fffffu;
    if (exp >= 143)
        return static_cast<std::uint16_t>(sign | (exp == 255 && frac ? 0x7e00 : 0x7c00));
    if (exp < 102)
        return sign;

    // Round to nearest, ties to even, including carry into the next exponent.
    const unsigned shift = exp < 113 ? 126 - exp : 13;
    const auto mantissa = exp < 113 ? frac | 0x800000u : frac;
    const auto base = exp < 113 ? 0u : ((exp - 112) << 10);
    const auto rounded = mantissa + (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | (base + (rounded >> shift)));
}

void dequantize(const BlockIQ2XS& block, std::span<float, QK_K> weights) noexcept {
    const float d = fp16_to_fp32(block.d);
    for (int g = 0; g < 16; ++g) {
        const float db = d * (0.5f + static_cast<float>(detail::scale(block, g))) * 0.25f;
        for (int j = 0; j < 16; ++j)
            weights[16 * g + j] = db * static_cast<float>(detail::weight(block.qs[2 * g + j / 8], j % 8));
    }
}

namespace {

struct Candidate {
    float norm2;
    float dot;
    std::uint16_t code;
};

using Choices = std::array<Candidate, iq2xs_grid.size()>;

// For each grid point, the cheapest parity repair flips the lane with
// the smallest |weight| * magnitude. This avoids a 128-way sign search.
void make_choices(const float* x, Choices& choices) noexcept {
    unsigned negative = 0;
    for (int j = 0; j < 8; ++j)
        negative |= static_cast<unsigned>(x[j] < 0) << j;
    const bool odd = (std::popcount(negative) & 1) != 0;
    for (unsigned i = 0; i < choices.size(); ++i) {
        float dot = 0, norm2 = 0, least = std::numeric_limits<float>::max();
        unsigned flip = 0;
        for (int j = 0; j < 8; ++j) {
            const auto mag = static_cast<float>((iq2xs_grid[i] >> (8 * j)) & 255);
            const float term = std::abs(x[j]) * mag;
            dot += term;
            norm2 += mag * mag;
            if (term < least) {
                least = term;
                flip = 1u << j;
            }
        }
        choices[i] = {norm2, odd ? dot - 2 * least : dot,
                      pack_entry(i, odd ? negative ^ flip : negative)};
    }
}

float select_code(const Choices& choices, float db, std::uint16_t& code) noexcept {
    float best = std::numeric_limits<float>::infinity();
    for (const auto& c : choices) {
        // Squared error minus the input energy shared by every candidate.
        const float cost = db * c.norm2 - 2 * c.dot;
        if (cost < best) {
            best = cost;
            code = c.code;
        }
    }
    return db * best;
}

} // namespace

BlockIQ2XS quantize_iq2xs(std::span<const float, QK_K> weights) noexcept {
    float peak = 0;
    for (float x : weights)
        peak = std::max(peak, std::abs(x));
    if (peak == 0)
        return {};

    // Try several super-block scales around the largest representable lane.
    // Evaluate all 16 local scales using the actual rounded FP16 value.
    constexpr std::array factors{0.75f, 1.0f, 1.25f, 1.5f, 2.0f, 3.0f};
    std::array<BlockIQ2XS, factors.size()> trials{};
    std::array<float, factors.size()> scores{};
    for (std::size_t t = 0; t < trials.size(); ++t) {
        const float d = peak / (43 * 3.875f) * factors[t];
        trials[t].d = fp32_to_fp16(std::min(d, 65504.0f));
    }
    for (int g = 0; g < 16; ++g) {
        Choices a, b;
        make_choices(weights.data() + 16 * g, a);
        make_choices(weights.data() + 16 * g + 8, b);
        for (std::size_t t = 0; t < trials.size(); ++t) {
            auto& block = trials[t];
            const float d = fp16_to_fp32(block.d);
            float best = std::numeric_limits<float>::infinity();
            unsigned scale = 0;
            for (unsigned s = 0; s < 16; ++s) {
                const float db = d * (static_cast<float>(s) + 0.5f) * 0.25f;
                std::uint16_t lo = 0, hi = 0;
                const float cost = select_code(a, db, lo) + select_code(b, db, hi);
                if (cost < best) {
                    best = cost;
                    scale = s;
                    block.qs[2 * g] = lo;
                    block.qs[2 * g + 1] = hi;
                }
            }
            scores[t] += best;
            block.scales[g / 2] |= static_cast<std::uint8_t>(scale << (4 * (g % 2)));
        }
    }
    return trials[std::min_element(scores.begin(), scores.end()) - scores.begin()];
}

Status quantize_q8_k(std::span<const float> input, std::span<BlockQ8K> output) noexcept {
    if (input.empty() || input.size() % QK_K)
        return Status::InvalidShape;
    if (output.size() < input.size() / QK_K)
        return Status::InsufficientBuffer;

    for (std::size_t i = 0; i < input.size() / QK_K; ++i) {
        const auto* x = input.data() + i * QK_K;
        auto& block = output[i];
        float peak = 0;
        for (std::size_t j = 0; j < QK_K; ++j)
            if (std::abs(x[j]) > std::abs(peak))
                peak = x[j];
        if (peak == 0) {
            block = {};
            continue;
        }
        block.d = peak * (-1.0f / 128);
        const float inv = -128.0f / peak;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 16 * g; j < 16 * (g + 1); ++j) {
                const float v = std::isfinite(inv) ? x[j] * inv : (x[j] / peak) * -128;
                const float q = std::nearbyint(v);
                // Explicit comparisons also keep NaNs out of integer conversions.
                const auto code = static_cast<std::int8_t>(q >= -128 ? std::min(q, 127.0f) : -128);
                block.qs[j] = code;
                sum += code;
            }
            block.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return Status::Ok;
}

Status gemv_reference(const MatrixView& weights, std::span<const float> input,
                      std::span<float> output, std::size_t m) noexcept {
    if (!weights.valid() || !detail::valid_batch(m))
        return Status::InvalidShape;
    if (input.size() / m < weights.cols || output.size() / m < weights.rows)
        return Status::InsufficientBuffer;

    std::array<float, QK_K> decoded;
    for (std::size_t r = 0; r < weights.rows; ++r) {
        const auto* row = weights.data.data() + r * weights.stride_bytes;
        float sums[max_batch]{};
        for (std::size_t b = 0; b < weights.cols / QK_K; ++b) {
            dequantize(detail::load_block(row + b * sizeof(BlockIQ2XS)), decoded);
            for (std::size_t t = 0; t < m; ++t)
                for (std::size_t j = 0; j < QK_K; ++j)
                    sums[t] += decoded[j] * input[t * weights.cols + b * QK_K + j];
        }
        for (std::size_t t = 0; t < m; ++t)
            output[t * weights.rows + r] = sums[t];
    }
    return Status::Ok;
}

} // namespace avx_iq2xs
