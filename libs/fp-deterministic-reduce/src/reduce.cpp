// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(FP_REDUCE_HAS_AVX2) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace fp_reduce {
namespace {

using detail::Lanes;

bool cpu_supports_avx2_fma() noexcept {
#if !defined(FP_REDUCE_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 27) | (1 << 28) | (1 << 12);  // OSXSAVE, AVX, FMA
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;  // OS must preserve both XMM and YMM state.
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // Both compiler builtins include the OS check for usable AVX registers.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

// Promote an unpaired node unchanged, avoiding an artificial +0 at the tail.
template<class T, class Merge>
T fold(T* nodes, std::size_t count, Merge merge) {
    if (count == 0) {
        return T{};
    }
    while (count > 1) {
        const auto pairs = count / 2;
        for (std::size_t i = 0; i < pairs; ++i) {
            nodes[i] = merge(nodes[2 * i], nodes[2 * i + 1]);
        }
        if (count % 2 != 0) {
            nodes[pairs] = nodes[count - 1];
        }
        count = pairs + count % 2;
    }
    return nodes[0];
}

// Workers only assign leaves. Neither their boundaries nor their completion
// order can introduce a rounding point into the tree.
template<class Leaf, class Merge>
auto reduce_blocks(std::size_t count, std::size_t workers, Leaf leaf, Merge merge) {
    if (count == 1) {
        return leaf(0);
    }
    std::vector<decltype(leaf(0))> nodes(count);
    workers = std::clamp(workers, std::size_t{1}, count);
    const auto fill = [&](std::size_t worker) {
        const auto width = count / workers;
        const auto extra = count % workers;
        const auto first = worker * width + std::min(worker, extra);
        const auto last = first + width + (worker < extra);
        for (std::size_t i = first; i < last; ++i) {
            nodes[i] = leaf(i);
        }
    };
    {
        std::vector<std::jthread> threads;
        threads.reserve(workers - 1);
        for (std::size_t i = 1; i < workers; ++i) {
            threads.emplace_back(fill, i);
        }
        fill(0);
    }  // Join before reading any other worker's nodes.
    return fold(nodes.data(), count, merge);
}

template<class T>
T quiet(T value) noexcept {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr Bits mask = Bits{1} << (std::numeric_limits<T>::digits - 2);
    return std::bit_cast<T>(std::bit_cast<Bits>(value) | mask);
}

template<class T>
struct Accumulator {
    T sum{};
    T error{};

    void add(T value) noexcept {
        const T next = sum + value;
        error += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                  : (value - next) + sum;
        sum = next;
    }

    void merge(Accumulator other) noexcept {
        add(other.sum);
        add(other.error);
    }
};

template<class T>
T exceptional_sum(std::span<const T> x) {
    bool positive_inf = false, negative_inf = false;
    for (T a : x) {
        if (std::isnan(a)) {
            return quiet(a);
        }
        if (std::isinf(a)) {
            (std::signbit(a) ? negative_inf : positive_inf) = true;
        }
    }
    if (positive_inf && negative_inf) {
        return std::numeric_limits<T>::quiet_NaN();
    }
    if (positive_inf || negative_inf) {
        return negative_inf ? -std::numeric_limits<T>::infinity()
                            : std::numeric_limits<T>::infinity();
    }
    // A finite input overflowed a lane or merge. Leave headroom for every
    // input and do one ordered, compensated retry before restoring the scale.
    const int shift = static_cast<int>(std::bit_width(x.size()));
    Accumulator<T> scaled;
    for (T a : x) {
        scaled.add(std::scalbn(a, -shift));
    }
    return std::scalbn(scaled.sum + scaled.error, shift);
}

template<class T>
Lanes<T> scalar_neumaier(const T* x, std::size_t n) noexcept {
    Lanes<T> lanes{};
    while (n >= lanes.width) {
        for (std::size_t i = 0; i < lanes.width; ++i) {
            Accumulator<T> lane{lanes.sums[i], lanes.errors[i]};
            lane.add(x[i]);
            lanes.sums[i] = lane.sum;
            lanes.errors[i] = lane.error;
        }
        x += lanes.width;
        n -= lanes.width;
    }
    return lanes;
}

// The tail continues in the same lanes on both backends. Never round away
// a lane's correction before merging it into the next accumulator.
template<class T>
Accumulator<T> finish_lanes(const Lanes<T>& lanes, std::span<const T> tail) noexcept {
    Accumulator<T> result;
    for (std::size_t i = 0; i < lanes.width; ++i) {
        Accumulator<T> lane{lanes.sums[i], lanes.errors[i]};
        if (i < tail.size()) {
            lane.add(tail[i]);
        }
        result.merge(lane);
    }
    return result;
}

template<class T>
T neumaier(std::span<const T> x, Options options) {
    if (x.empty()) {
        return T{0};
    }
    auto kernel = &scalar_neumaier<T>;
#ifdef FP_REDUCE_HAS_AVX2
    if (resolve_backend(options.backend) == Backend::AVX2) {
        kernel = detail::avx_neumaier;
    }
#endif
    constexpr std::size_t tile = 1024;
    const auto result = reduce_blocks(1 + (x.size() - 1) / tile, options.workers,
        [&](std::size_t i) {
            const auto start = i * tile;
            const auto chunk = x.subspan(start, std::min(tile, x.size() - start));
            const auto lanes = kernel(chunk.data(), chunk.size());
            return finish_lanes(lanes, chunk.last(chunk.size() % lanes.width));
        },
        [](Accumulator<T> a, Accumulator<T> b) {
            a.merge(b);
            return a;
        });
    const T sum = result.sum + result.error;
    if (!std::isfinite(sum)) {
        return exceptional_sum(x);
    }
    if (sum == 0 && std::all_of(x.begin(), x.end(), [](T a) {
            return a == 0 && std::signbit(a);
        })) {
        return -T{0};
    }
    return sum;
}

template<bool Dot>
double term(const float* x, const float* y, std::size_t i) noexcept {
    if constexpr (Dot) {
        return static_cast<double>(x[i]) * y[i];
    }
    return x[i];
}

template<bool Dot>
double scalar_block(const float* x, const float* y) noexcept {
    double lanes[4];
    for (std::size_t lane = 0; lane < 4; ++lane) {
        lanes[lane] = detail::block_trees([&](int offset) {
            const auto i = lane + static_cast<std::size_t>(offset);
            return term<Dot>(x, y, i) + term<Dot>(x, y, i + 4);
        }, [](double a, double b) { return a + b; });
    }
    return detail::finish_block(lanes);
}

template<bool Dot>
double tree(std::span<const float> x, std::span<const float> y, Options options) {
    if (x.empty()) {
        return 0.0;
    }
    auto kernel = &scalar_block<Dot>;
#ifdef FP_REDUCE_HAS_AVX2
    if (resolve_backend(options.backend) == Backend::AVX2) {
        kernel = Dot ? detail::avx_dot_block : detail::avx_sum_block;
    }
#endif
    const auto add = [](double a, double b) { return a + b; };
    return reduce_blocks(1 + (x.size() - 1) / block_size, options.workers,
        [&](std::size_t i) {
            const auto start = i * block_size;
            const auto n = x.size() - start;
            if (n >= block_size) {
                return kernel(x.data() + start, Dot ? y.data() + start : nullptr);
            }
            double tail[block_size];
            for (std::size_t j = 0; j < n; ++j) {
                tail[j] = term<Dot>(x.data(), y.data(), start + j);
            }
            return fold(tail, n, add);
        }, add);
}

// SIMD instructions can select different NaN payloads. Restore the first
// input NaN in logical order, or use one canonical NaN for invalid arithmetic.
float tree_nan(std::span<const float> x, std::span<const float> y = {}) noexcept {
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::isnan(x[i])) {
            return quiet(x[i]);
        }
        if (!y.empty() && std::isnan(y[i])) {
            return quiet(y[i]);
        }
    }
    return std::numeric_limits<float>::quiet_NaN();
}

}  // namespace

Backend resolve_backend(Backend requested) noexcept {
    static const bool supported = cpu_supports_avx2_fma();
    return supported && requested != Backend::Scalar ? Backend::AVX2 : Backend::Scalar;
}

float neumaier_sum_f32(std::span<const float> x, Options options) {
    return neumaier(x, options);
}

double neumaier_sum_f64(std::span<const double> x, Options options) {
    return neumaier(x, options);
}

float pairwise_tree_sum_f32(std::span<const float> x, Options options) {
    const double sum = tree<false>(x, {}, options);
    return std::isnan(sum) ? tree_nan(x) : static_cast<float>(sum);
}

float deterministic_dot_f32(std::span<const float> x, std::span<const float> y, Options options) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("dot product requires equal lengths");
    }
    const double sum = tree<true>(x, y, options);
    return std::isnan(sum) ? tree_nan(x, y) : static_cast<float>(sum);
}

float reproducible_rms_norm_scale(std::span<const float> row, float epsilon, Options options) {
    if (!std::isfinite(epsilon) || epsilon < 0) {
        throw std::invalid_argument("epsilon must be finite and nonnegative");
    }
    if (row.empty()) {
        return 0.0f;
    }
    const double sum = tree<true>(row, row, options);
    if (std::isnan(sum)) {
        return tree_nan(row);
    }
    return static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(row.size()) + epsilon));
}

}  // namespace fp_reduce
