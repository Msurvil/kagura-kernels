// SPDX-License-Identifier: MIT
#include "kernels.hpp"

namespace kv_int8::detail {
namespace {
template<class Row>
struct Scalar {
    static constexpr auto D = Row::dim;

    static void pack(const float* x, Row& row) noexcept {
        float lo = x[0], hi = x[0];
        for (std::size_t i = 1; i < D; ++i) {
            lo = std::min(lo, x[i]);
            hi = std::max(hi, x[i]);
        }
        const float inv = prepare(lo, hi, x, row);
        if (inv == 0) return;
        for (std::size_t i = 0; i < D; ++i) {
            const float q = std::nearbyint((x[i] - offset(row)) * inv);
            if constexpr (asymmetric<Row>)
                row.data[i] = static_cast<std::uint8_t>(std::clamp(q, 0.0f, 255.0f));
            else
                row.data[i] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
        }
    }

    static float dequant(const Row& row, std::size_t i) noexcept {
        if constexpr (asymmetric<Row>) return std::fma(static_cast<float>(row.data[i]), row.scale, row.zero_point);
        return row.data[i] * row.scale;
    }

    static void unpack(const Row& row, float* out) noexcept {
        for (std::size_t i = 0; i < D; ++i) out[i] = dequant(row, i);
    }

    static float dot(const float* q, const Row& k) noexcept {
        float sum = 0;
        for (std::size_t i = 0; i < D; ++i) {
            if constexpr (asymmetric<Row>) sum += q[i] * dequant(k, i);
            else sum += q[i] * k.data[i];
        }
        if constexpr (asymmetric<Row>) return sum;
        return sum * k.scale;
    }

    static void accum(float* out, float w, const Row& v) noexcept {
        for (std::size_t i = 0; i < D; ++i) out[i] += w * dequant(v, i);
    }
};
} // namespace

constinit const Tables scalar_tables = make_tables<Scalar>(std::type_identity<Tables>{});

int scalar_dot(const std::int8_t* q, const std::int8_t* k, std::size_t d) noexcept {
    int sum = 0;
    for (std::size_t i = 0; i < d; ++i) sum += q[i] * k[i];
    return sum;
}
} // namespace kv_int8::detail
