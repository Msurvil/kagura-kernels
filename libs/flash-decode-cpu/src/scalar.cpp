// SPDX-License-Identifier: MIT
#include "kernel.hpp"

#include <bit>

namespace fdc::detail {
namespace {

float from_half(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (bits & 0x8000U) << 16;
    const auto exponent = (bits >> 10) & 31U;
    const auto fraction = bits & 1023U;
    if (exponent == 0) {
        const auto x = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -x : x;
    }
    const auto exp32 = exponent == 31 ? 255U : exponent + 112U;
    return std::bit_cast<float>(sign | (exp32 << 23) | (fraction << 13));
}

template<KVType Type>
float load(Element<Type> x) noexcept {
    if constexpr (Type == KVType::FP32) {
        return x;
    } else if constexpr (Type == KVType::FP16) {
        return from_half(x);
    } else {
        return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16);
    }
}

struct ScalarOps {
    static void prefetch(const void*, std::size_t) noexcept {}

    template<KVType Type, std::size_t Heads>
    static void dot(const float* query, const Element<Type>* key, std::size_t dim,
                    double* scores) noexcept {
        double sums[Heads]{};
        for (std::size_t i = 0; i < dim; ++i) {
            const double k = load<Type>(key[i]);
            for (std::size_t h = 0; h < Heads; ++h) sums[h] += k * query[h * dim + i];
        }
        std::copy_n(sums, Heads, scores);
    }

    template<KVType Type, std::size_t Heads>
    static void add(const Element<Type>* value, std::size_t dim, const double* weights,
                    double (&acc)[Heads][max_dim]) noexcept {
        for (std::size_t i = 0; i < dim; ++i) {
            const double v = load<Type>(value[i]);
            for (std::size_t h = 0; h < Heads; ++h) acc[h][i] += weights[h] * v;
        }
    }
};

}  // namespace

void scalar(const Params& p, std::size_t begin, std::size_t end, Split out) noexcept {
    dispatch_type<ScalarOps>(p, begin, end, out);
}

}  // namespace fdc::detail
