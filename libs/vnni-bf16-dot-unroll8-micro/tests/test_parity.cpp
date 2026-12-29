#include "support.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace test {

double relative_error(float value, double gold) {
    if (gold == 0.0) {
        return value == 0.0f ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::abs((static_cast<double>(value) - gold) / gold);
}

template<class T>
void cancellation() {
    // The low-order terms are below one FP32 ulp of the leading pair.
    // They arrive in separate vector groups and in the padded tail.
    constexpr vnni::shape d{7, 131, 8};
    std::array<vnni::bf16, d.rows * d.k> w{};
    std::array<T, d.tokens * d.k> x{};
    std::array<float, d.tokens * d.rows> y{};
    for (std::size_t r = 0; r < d.rows; ++r) {
        std::fill_n(w.data() + r * d.k, d.k, vnni::bf16::from_float(static_cast<float>(r + 1)));
    }
    for (std::size_t t = 0; t < d.tokens; ++t) {
        auto* a = x.data() + t * d.k;
        a[0] = test::encode<T>(0x1p27f);
        a[1] = test::encode<T>(-0x1p27f);
        a[2] = test::encode<T>(1.0f);
        a[65] = test::encode<T>(8.0f);
        a[130] = test::encode<T>(static_cast<float>(t) - 1.0f);
    }
    for (auto mode : test::kernels) {
        test::check(vnni::gemv(d, w, x, y, mode));
        for (std::size_t t = 0; t < d.tokens; ++t) {
            for (std::size_t r = 0; r < d.rows; ++r) {
                test::check(y[t * d.rows + r] == static_cast<float>((8 + t) * (r + 1)));
            }
        }
    }
}

template<class T>
void parity(const char* type) {
    constexpr std::size_t rows = 11;
    constexpr std::size_t widths[] = {
        1, 3, 7, 8, 9, 15, 31, 32, 33, 55, 63, 64, 65, 72, 119, 127, 128, 129,
        255, 257, 511, 1024, 1027, 2304, 4095, 5120, 5123, 16385
    };
    test::generator rng{0x51a33dc7u};
    std::array<double, test::kernels.size()> maxima{};
    for (auto k : widths) {
        std::vector<vnni::bf16> w(rows * k);
        std::vector<T> x(8 * k);
        std::vector<float> y(8 * rows);
        std::vector<double> ref(8 * rows);
        for (std::size_t m = 1; m <= 8; ++m) {
            const vnni::shape dims{rows, k, m};
            for (auto& v : w) {
                v = vnni::bf16::from_float(rng.next());
            }
            for (auto& v : x) {
                v = test::encode<T>(rng.next());
            }
            test::check(vnni::gemv_reference(dims, w, x, ref));
            for (std::size_t j = 0; j < test::kernels.size(); ++j) {
                test::check(vnni::gemv(dims, w, x, y, test::kernels[j]));
                for (std::size_t i = 0; i < m * rows; ++i) {
                    const double error = test::relative_error(y[i], ref[i]);
                    if (!(error <= 1e-5)) {
                        std::fprintf(stderr, "%s kernel=%zu k=%zu m=%zu index=%zu float=%.9g "
                            "gold=%.17g rel_err=%.9g\n", type, j, k, m, i, y[i], ref[i], error);
                        std::abort();
                    }
                    maxima[j] = (std::max)(maxima[j], error);
                }
            }
        }
    }
    std::printf("%s max_rel_err by kernel", type);
    for (auto e : maxima) {
        std::printf(" %.4g", e);
    }
    std::printf("\n");
}

} // namespace test

int main() {
    std::printf("AVX2+FMA %s\n", vnni::has_avx2_fma() ? "enabled" : "disabled");
    test::cancellation<float>();
    test::cancellation<vnni::bf16>();
    test::parity<float>("FP32");
    test::parity<vnni::bf16>("BF16");
}
