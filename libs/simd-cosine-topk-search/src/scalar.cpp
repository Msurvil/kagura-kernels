#include "kernels.hpp"

namespace simd_cosine::detail {
namespace {

struct Scalar {
    static void scale(float* row, std::size_t d, double factor) noexcept {
        for (std::size_t i = 0; i < d; ++i) {
            row[i] = static_cast<float>(row[i] * factor);
        }
    }

    static float absmax(const float* row, std::size_t d) noexcept {
        float peak = 0.0f;
        for (std::size_t i = 0; i < d; ++i) {
            peak = std::max(peak, std::abs(row[i]));
        }
        return peak;
    }

    static void encode(const float* row, std::size_t d, float scale,
                       std::int8_t* dest) noexcept {
        for (std::size_t i = 0; i < d; ++i) {
            dest[i] = quantize_one(row[i], scale);
        }
    }

    // A binary32 product fits exactly in binary64. Match the eight lanes
    // and reduction tree used by AVX2, even on CPUs without hardware FMA.
    template <std::size_t Count>
    static void dot(const float* row, const float* queries, std::size_t d,
                    double* sums) noexcept {
        double lanes[Count][8]{};
        std::size_t i = 0;
        for (; i + 8 <= d; i += 8) {
            for (std::size_t j = 0; j < Count; ++j) {
                for (std::size_t t = 0; t < 8; ++t) {
                    lanes[j][t] += static_cast<double>(row[i + t]) * queries[j * d + i + t];
                }
            }
        }
        for (std::size_t j = 0; j < Count; ++j) {
            const auto& a = lanes[j];
            sums[j] = ((a[0] + a[4]) + (a[2] + a[6])) +
                      ((a[1] + a[5]) + (a[3] + a[7]));
            for (std::size_t t = i; t < d; ++t) {
                sums[j] += static_cast<double>(row[t]) * queries[j * d + t];
            }
        }
    }

    template <std::size_t Count>
    static void dot(const std::int8_t* row, const std::int8_t* queries, std::size_t d,
                    std::int64_t* sums) noexcept {
        std::fill_n(sums, Count, std::int64_t{0});
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = 0; j < Count; ++j) {
                sums[j] += row[i] * queries[j * d + i];
            }
        }
    }
};

} // namespace
constinit const Kernels scalar = make_kernels<Scalar>();
} // namespace simd_cosine::detail
