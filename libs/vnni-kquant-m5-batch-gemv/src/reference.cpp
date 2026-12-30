#include "internal.hpp"
#include <algorithm>

namespace kquant {
namespace {
// This decoder is confined to the scalar oracles. Index directly by logical position.
template<Weight W>
int code(const W& w, std::size_t g, unsigned j) noexcept {
    const auto byte = 4 * g + j % 4;
    const auto stripe = j / 4;
    const int lo = (w.low[32 * (stripe / 2) + byte] >> (4 * (stripe % 2))) & 15;
    if constexpr (std::same_as<W, SB5>)
        return lo + 16 * ((w.high[byte] >> stripe) & 1);
    if constexpr (std::same_as<W, SB6>)
        return lo + 16 * ((w.high[32 * (stripe / 4) + byte] >> (2 * (stripe % 4))) & 3);
    return lo;
}

template<class T, Weight W>
T offset(const W& w, std::size_t g) noexcept {
    if constexpr (std::same_as<W, SB6>) return T(-32) * (T(w.scale) * w.scales[g]);
    else return -T(w.min_scale) * w.mins[g];
}

float reduce(const float* x) noexcept {
    return ((x[0] + x[4]) + (x[1] + x[5])) + ((x[2] + x[6]) + (x[3] + x[7]));
}

template<Weight W, std::size_t M>
void scalar_batch(const detail::Job& job, std::size_t begin, std::size_t end) noexcept {
    const auto width = job.shape.columns / 256;
    const auto* weights = static_cast<const W*>(job.weights);
    for (auto row = begin; row < end; ++row) {
        for (std::size_t first = 0; first < width; first += detail::slice_blocks) {
            const auto limit = std::min(first + detail::slice_blocks, width);
            float accum[M][8]{};
            for (auto b = first; b < limit; ++b) {
                const W& w = weights[row * width + b];
                for (unsigned g = 0; g < 8; ++g) {
                    const auto* x = job.input + 8 * b + g;
                    int dot[M]{};
                    for (unsigned j = 0; j < 32; ++j) {
                        const int u = code(w, g, j);
                        for (std::size_t m = 0; m < M; ++m)
                            dot[m] += u * x[m * width * 8].qs[j];
                    }
                    const float scale = w.scale * w.scales[g];
                    const float bias = offset<float>(w, g);
                    for (std::size_t m = 0; m < M; ++m) {
                        const auto& q = x[m * width * 8];
                        accum[m][g] += (scale * q.scale) * dot[m] + (bias * q.scale) * q.sum_q;
                    }
                }
            }
            for (std::size_t m = 0; m < M; ++m) {
                auto& y = job.output[row * M + m];
                const float part = reduce(accum[m]);
                y = first ? y + part : part;
            }
        }
    }
}
} // namespace

template<Weight W>
void detail::scalar(const Job& job, std::size_t begin, std::size_t end) noexcept {
    static constexpr Kernel batches[]{
        scalar_batch<W, 1>, scalar_batch<W, 2>, scalar_batch<W, 3>, scalar_batch<W, 4>,
        scalar_batch<W, 5>, scalar_batch<W, 6>, scalar_batch<W, 7>, scalar_batch<W, 8>};
    batches[job.shape.tokens - 1](job, begin, end);
}

template<Weight W, std::floating_point T>
void float_reference(Shape shape, std::span<const W> weights, std::span<const float> activations,
                     std::span<T> output) requires (std::same_as<T, float> || std::same_as<T, double>) {
    detail::validate(shape, weights.size(), activations.size(), output.size(), 1);
    const auto width = shape.columns / 256;
    for (std::size_t r = 0; r < shape.rows; ++r) {
        for (std::size_t m = 0; m < shape.tokens; ++m) {
            T sum = 0;
            for (std::size_t b = 0; b < width; ++b) {
                const W& w = weights[r * width + b];
                for (unsigned g = 0; g < 8; ++g) {
                    const T scale = T(w.scale) * w.scales[g];
                    const T bias = offset<T>(w, g);
                    const float* x = activations.data() + m * shape.columns + 256 * b + 32 * g;
                    for (unsigned j = 0; j < 32; ++j)
                        sum += (scale * code(w, g, j) + bias) * T(x[j]);
                }
            }
            output[r * shape.tokens + m] = sum;
        }
    }
}

#define KQUANT_INSTANTIATE(W) \
    template void detail::scalar<W>(const detail::Job&, std::size_t, std::size_t) noexcept; \
    template void float_reference<W, float>(Shape, std::span<const W>, std::span<const float>, std::span<float>); \
    template void float_reference<W, double>(Shape, std::span<const W>, std::span<const float>, std::span<double>)
KQUANT_INSTANTIATE(SB4);
KQUANT_INSTANTIATE(SB5);
KQUANT_INSTANTIATE(SB6);
#undef KQUANT_INSTANTIATE
} // namespace kquant
