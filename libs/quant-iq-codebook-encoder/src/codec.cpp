#include <iq/codec.hpp>

#include "search.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace iq {
namespace {

using detail::symbol;
constexpr unsigned subblocks = block_size / subblock_size;
constexpr unsigned vectors = block_size / vector_size;
constexpr unsigned index_start = 4;
constexpr unsigned sign_start = index_start + vectors;
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

template<format F>
struct layout {
    static constexpr unsigned sign_bits = F == format::ternary ? 1 : 4;
    static constexpr unsigned scale_bits = F == format::ternary ? 4 : 6;
    static constexpr unsigned scale_start = sign_start + vectors * sign_bits / 8;
    static constexpr unsigned max_q = (1u << scale_bits) - 1;
    static constexpr unsigned max_level = F == format::ternary ? 1 : 3;
    static constexpr double max_d = double(std::numeric_limits<float>::max()) / (max_q * max_level);
    static_assert(scale_start + subblocks * scale_bits / 8 == sizeof(block<F>));
};

// Fields are numbered from the least significant bit of the first byte.
// The only crossing fields are six-bit scales starting at bit four or six.
template<unsigned Bits>
void put(std::uint8_t* dst, unsigned i, unsigned value) noexcept {
    const unsigned pos = i * Bits / 8, shift = i * Bits % 8;
    dst[pos] |= static_cast<std::uint8_t>(value << shift);
    if (shift + Bits > 8) {
        dst[pos + 1] |= static_cast<std::uint8_t>(value >> (8 - shift));
    }
}

template<unsigned Bits>
unsigned get(const std::uint8_t* src, unsigned i) noexcept {
    const unsigned pos = i * Bits / 8, shift = i * Bits % 8;
    unsigned bits = src[pos];
    if (shift + Bits > 8) {
        bits |= unsigned(src[pos + 1]) << 8;
    }
    return (bits >> shift) & ((1u << Bits) - 1);
}

struct assignment {
    float d{};
    unsigned q[subblocks]{};
    symbol codes[vectors]{};
};

template<format F>
block<F> pack(const assignment& fit) noexcept {
    using L = layout<F>;
    block<F> result{};
    if (fit.d == 0) {
        return result;
    }
    auto* bytes = result.bytes.data();
    const auto bits = std::bit_cast<std::uint32_t>(fit.d);
    for (unsigned i = 0; i < 4; ++i) {
        bytes[i] = static_cast<std::uint8_t>(bits >> (8 * i));
    }
    for (unsigned j = 0; j < subblocks; ++j) {
        put<L::scale_bits>(bytes + L::scale_start, j, fit.q[j]);
    }
    for (unsigned v = 0; v < vectors; ++v) {
        bytes[index_start + v] = fit.codes[v].index;
        put<L::sign_bits>(bytes + sign_start, v, fit.codes[v].signs);
    }
    return result;
}

template<format F>
bool unpack(const block<F>& input, std::span<float> output) noexcept {
    using L = layout<F>;
    if (output.size() != block_size) {
        return false;
    }
    const auto* bytes = input.bytes.data();
    std::uint32_t bits = 0;
    for (unsigned i = 0; i < 4; ++i) {
        bits |= std::uint32_t(bytes[i]) << (8 * i);
    }
    const double d = std::bit_cast<float>(bits);
    if (!std::isfinite(d) || d < 0 || d > L::max_d) {
        return false;
    }
    for (unsigned j = 0; j < subblocks; ++j) {
        const double scale = d * get<L::scale_bits>(bytes + L::scale_start, j);
        for (unsigned v = 2 * j; v < 2 * j + 2; ++v) {
            const auto signs = get<L::sign_bits>(bytes + sign_start, v);
            const auto lanes = detail::expand<F>({bytes[index_start + v],
                                                   static_cast<std::uint8_t>(signs)});
            for (unsigned k = 0; k < vector_size; ++k) {
                output[v * vector_size + k] = static_cast<float>(scale * lanes[k]);
            }
        }
    }
    return true;
}

template<format F>
float quantize_d(double d) noexcept {
    // Round into the range for which even the largest lattice coordinate is finite.
    const auto rounded = static_cast<float>(std::clamp(
        d, double(std::numeric_limits<float>::denorm_min()), layout<F>::max_d));
    return rounded <= layout<F>::max_d ? rounded
        : std::bit_cast<float>(std::bit_cast<std::uint32_t>(rounded) - 1u);
}

template<format F>
unsigned quantize_q(double q) noexcept {
    return static_cast<unsigned>(std::clamp(q + 0.5, 0.0, double(layout<F>::max_q)));
}

template<format F>
bool initialize(std::span<const float> x, std::span<const float> weights,
                assignment& fit) noexcept {
    // Target a typical Gaussian magnitude for each alphabet before fitting.
    constexpr double rms_factor = F == format::ternary ? 1.22 : 0.52;
    double scales[subblocks]{};
    double peak = 0;
    for (unsigned j = 0; j < subblocks; ++j) {
        double energy = 0, mass = 0;
        for (unsigned i = j * subblock_size; i < (j + 1) * subblock_size; ++i) {
            const double value = x[i], w = weights.empty() ? 1.0 : weights[i];
            if (!std::isfinite(value) || !std::isfinite(w) || w < 0) {
                return false;
            }
            energy += w * value * value;
            mass += w;
        }
        scales[j] = mass == 0 ? 0 : rms_factor * std::sqrt(energy / mass);
        peak = std::max(peak, scales[j]);
    }
    if (peak != 0) {
        fit.d = quantize_d<F>(peak / layout<F>::max_q);
        for (unsigned j = 0; j < subblocks; ++j) {
            fit.q[j] = quantize_q<F>(scales[j] / fit.d);
        }
    }
    return true;
}

template<format F>
bool fit_block(std::span<const float> x, block<F>& output,
               std::span<const float> weights, options config) noexcept {
    if (x.size() != block_size || (!weights.empty() && weights.size() != block_size) ||
        config.iterations == 0) {
        return false;
    }
    const auto search = detail::select(F, config.search);
    assignment fit{};
    if (!search || !initialize<F>(x, weights, fit)) {
        return false;
    }

    assignment best{};
    double best_error = std::numeric_limits<double>::infinity();
    for (unsigned pass = 0; pass < config.iterations && fit.d > 0; ++pass) {
        double numerator = 0, denominator = 0;
        bool changed = false;
        vector8 coords[vectors];
        for (unsigned j = 0; j < subblocks; ++j) {
            const double scale = double(fit.d) * fit.q[j];
            double dot = 0, norm = 0;
            for (unsigned v = 2 * j; v < 2 * j + 2; ++v) {
                const auto base = v * vector_size;
                fit.codes[v] = detail::nearest<F>(x.data() + base,
                    weights.empty() ? nullptr : weights.data() + base, scale, search);
                coords[v] = detail::expand<F>(fit.codes[v]);
                for (unsigned k = 0; k < vector_size; ++k) {
                    const auto i = base + k;
                    const double w = weights.empty() ? 1.0 : weights[i];
                    const double c = coords[v][k];
                    dot += w * c * x[i];
                    norm += w * c * c;
                }
            }

            // Each integer q has its own convex quadratic at fixed d.
            const unsigned q = norm == 0 ? 0 : quantize_q<F>(dot / (norm * fit.d));
            changed |= q != fit.q[j];
            fit.q[j] = q;
            numerator += q * dot;
            denominator += q * q * norm;
        }
        if (denominator == 0) {
            break;
        }
        // Refit the common step for the newly quantized subblocks.
        const float next = quantize_d<F>(numerator / denominator);
        changed |= next != fit.d;
        fit.d = next;

        // Compare actual rounded reconstructions so an extra pass cannot
        // worsen the chosen result even at a floating-point boundary.
        double error = 0;
        for (unsigned v = 0; v < vectors; ++v) {
            const double scale = double(fit.d) * fit.q[v / 2];
            for (unsigned k = 0; k < vector_size; ++k) {
                const auto i = v * vector_size + k;
                const double delta = double(x[i]) - static_cast<float>(scale * coords[v][k]);
                const double w = weights.empty() ? 1.0 : weights[i];
                error += w * delta * delta;
            }
        }
        if (error < best_error) {
            best = fit;
            best_error = error;
        }
        if (!changed || error == 0) {
            break;
        }
    }
    output = pack<F>(best);
    return true;
}

} // namespace

vector8 codeword(format kind, std::uint8_t index, std::uint8_t signs) noexcept {
    return kind == format::ternary ? detail::expand<format::ternary>({index, signs})
                                   : detail::expand<format::quaternary>({index, signs});
}

bool encode(std::span<const float> values, block15& output,
            std::span<const float> importance, options config) noexcept {
    return fit_block(values, output, importance, config);
}

bool encode(std::span<const float> values, block20& output,
            std::span<const float> importance, options config) noexcept {
    return fit_block(values, output, importance, config);
}

bool decode(const block15& input, std::span<float> output) noexcept {
    return unpack(input, output);
}

bool decode(const block20& input, std::span<float> output) noexcept {
    return unpack(input, output);
}

} // namespace iq
