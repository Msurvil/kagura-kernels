// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace simd_dot;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using std::size_t;
using std::vector;

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::Auto};
constexpr size_t lengths[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 31,
                           32, 33, 63, 64, 128, 255, 1025, 4096, 5120};
constexpr float inf = std::numeric_limits<float>::infinity();

[[noreturn]] void fail(const char* condition, int line) {
    std::cerr << "Failed line " << line << "  " << condition << '\n';
    std::exit(EXIT_FAILURE);
}
#define CHECK(condition) do { if (!(condition)) fail(#condition, __LINE__); } while (false)

void near(double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << std::setprecision(12) << "Expected " << expected << " within "
                  << tolerance << ", got " << actual << '\n';
        std::exit(EXIT_FAILURE);
    }
}

struct Format {
    bool half;
    decltype(&float_to_fp16) encode;
    decltype(&fp16_to_float) decode;
    decltype(&fp32_to_fp16) pack;
    decltype(&fp16_to_fp32) unpack;
    decltype(&dot_fp16_fp32) mixed;
    decltype(&dot_fp16_fp16) same;
    decltype(&gemv_fp16_fp32) gemv;
};

constexpr Format formats[]{
    {true, float_to_fp16, fp16_to_float, fp32_to_fp16, fp16_to_fp32,
     dot_fp16_fp32, dot_fp16_fp16, gemv_fp16_fp32},
    {false, float_to_bf16, bf16_to_float, fp32_to_bf16, bf16_to_fp32,
     dot_bf16_fp32, dot_bf16_bf16, gemv_bf16_fp32}
};

struct Samples {
    u32 state = 93461;
    u32 next() { return state = state * 1664525u + 1013904223u; }
    float value() { return static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f; }
};

// Independent expansion from the mathematical value of each encoding.
float reference_decode(u16 bits, bool half) {
    const int width = half ? 10 : 7;
    const int bias = half ? 15 : 127;
    const int exp = (bits & 0x7fff) >> width;
    const int frac = bits & ((1 << width) - 1);
    const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
    if (exp == 2 * bias + 1) {
        if (!frac) return sign * inf;
        const u32 payload = static_cast<u32>(frac) << (23 - width);
        return std::bit_cast<float>((bits & 0x8000 ? 0xffc00000u : 0x7fc00000u) | payload);
    }
    const int significand = frac + (exp ? 1 << width : 0);
    return sign * std::ldexp(static_cast<float>(significand), std::max(exp, 1) - bias - width);
}

void conversions() {
    constexpr size_t n = 65536;
    for (const auto& f : formats) {
        const u16 infinity = f.half ? 0x7c00 : 0x7f80;
        const u16 quiet = f.half ? 0x0200 : 0x0040;
        vector<u16> bits(n + 1), packed(n + 1), expected(n + 1);
        vector<float> wide(n + 1);
        for (size_t i = 1; i <= n; ++i) {
            bits[i] = static_cast<u16>(i - 1);
            const auto v = f.decode(bits[i]);
            const auto ref = reference_decode(bits[i], f.half);
            CHECK(std::bit_cast<u32>(v) == std::bit_cast<u32>(ref));
            const bool nan = (bits[i] & 0x7fff) > infinity;
            expected[i] = static_cast<u16>(bits[i] | (nan ? quiet : 0));
            CHECK(f.encode(v) == expected[i]);
        }
        for (const auto b : backends) {
            f.unpack(bits.data() + 1, wide.data() + 1, n, b);
            f.pack(wide.data() + 1, packed.data() + 1, n, b);
            CHECK(packed == expected);
            for (size_t i = 1; i <= n; ++i)
                CHECK(std::bit_cast<u32>(wide[i]) == std::bit_cast<u32>(f.decode(bits[i])));
        }

        // Both signs at, immediately below, and immediately above every halfway
        // point, including the transition from the largest finite value to Inf.
        vector<float> probes(1);
        vector<u16> answers(1);
        for (u16 lo = 0; lo < infinity; ++lo) {
            const auto hi = static_cast<u16>(lo + 1);
            const double left = reference_decode(lo, f.half);
            const double right = hi == infinity ? std::ldexp(1.0, f.half ? 16 : 128)
                                                : reference_decode(hi, f.half);
            const float mid = static_cast<float>((left + right) * 0.5);
            for (const int sign : {0, 0x8000}) {
                for (const float v : {std::nextafter(mid, 0.0f), mid, std::nextafter(mid, inf)}) {
                    const bool up = v > mid || (v == mid && (lo & 1));
                    probes.push_back(sign ? -v : v);
                    answers.push_back(static_cast<u16>(sign | (up ? hi : lo)));
                }
            }
        }
        for (const u32 payload : {1u, 0x1fffu, 0x3fffffu, 0x400001u, 0x7fffffu}) {
            for (const u32 base : {0x7f800000u, 0xff800000u}) {
                probes.push_back(std::bit_cast<float>(base | payload));
                answers.push_back(static_cast<u16>(((base >> 16) & 0x8000u) | infinity | quiet
                                                   | (payload >> (f.half ? 13 : 16))));
            }
        }
        packed.resize(probes.size());
        for (const auto b : backends) {
            f.pack(probes.data() + 1, packed.data() + 1, probes.size() - 1, b);
            CHECK(packed == answers);
        }
        for (const auto len : lengths) {
            vector<float> src(len + 1), dst(len + 1, -99);
            vector<u16> narrow(len + 1, 0x5555);
            Samples samples;
            for (auto& v : src) v = std::bit_cast<float>(samples.next());
            for (const auto b : backends) {
                f.pack(src.data() + 1, narrow.data() + 1, len, b);
                f.unpack(narrow.data() + 1, dst.data() + 1, len, b);
                CHECK(dst[0] == -99 && narrow[0] == 0x5555);
                for (size_t i = 1; i <= len; ++i) {
                    CHECK(narrow[i] == f.encode(src[i]));
                    CHECK(std::bit_cast<u32>(dst[i]) == std::bit_cast<u32>(f.decode(narrow[i])));
                }
            }
        }
    }
    std::cout << "Checked all 65536 encodings and all rounding boundaries per format\n";
}

struct Reference {
    double sum = 0, magnitude = 0;
    void add(float x, float y) {
        const double product = static_cast<double>(x) * y;
        sum += product;
        magnitude += std::abs(product);
    }
    // Different FMA/reduction orders can differ even for a near-zero sum.
    double tolerance() const { return 2e-6 * std::abs(sum) + 2e-7 * magnitude + 1e-12; }
};

void dots() {
    Samples samples;
    for (const auto& f : formats) {
        for (const auto n : lengths) {
            vector<u16> a(n + 1), b(n + 1);
            vector<float> x(n + 1);
            Reference mixed, same;
            for (size_t i = 1; i <= n; ++i) {
                a[i] = f.encode(samples.value());
                x[i] = samples.value();
                b[i] = f.encode(x[i]);
                mixed.add(f.decode(a[i]), x[i]);
                same.add(f.decode(a[i]), f.decode(b[i]));
            }
            float scalar_mixed = 0, scalar_same = 0;
            for (const auto backend : backends) {
                const float m = f.mixed(a.data() + 1, x.data() + 1, n, backend);
                const float s = f.same(a.data() + 1, b.data() + 1, n, backend);
                near(m, mixed.sum, mixed.tolerance());
                near(s, same.sum, same.tolerance());
                if (backend == Backend::Scalar) {
                    scalar_mixed = m;
                    scalar_same = s;
                } else {
                    near(m, scalar_mixed, 2 * mixed.tolerance());
                    near(s, scalar_same, 2 * same.tolerance());
                }
            }
        }
    }
}

void gemv() {
    Samples samples;
    constexpr size_t rows = 5;
    for (const auto& f : formats) {
        for (const auto backend : backends) {
            float guard = 42;
            CHECK(!f.gemv(nullptr, nullptr, &guard, rows, 2, 0, backend));
            CHECK(!f.gemv(nullptr, nullptr, &guard, rows, 2, 9, backend));
            CHECK(guard == 42);
            CHECK(f.gemv(nullptr, nullptr, nullptr, 0, 1, 3, backend));
        }
        for (const auto cols : lengths) {
            vector<u16> w(rows * cols + 1);
            for (auto& v : w) v = f.encode(samples.value());
            for (size_t m = 1; m <= 8; ++m) {
                vector<float> x(m * cols + 1), scalar(m * rows + 1);
                for (auto& v : x) v = samples.value();
                vector<Reference> ref(m * rows);
                for (size_t j = 0; j < m; ++j)
                    for (size_t r = 0; r < rows; ++r)
                        for (size_t c = 0; c < cols; ++c)
                            ref[j * rows + r].add(f.decode(w[1 + r * cols + c]), x[1 + j * cols + c]);

                for (const auto backend : backends) {
                    vector<float> y(m * rows + 1, -1234);
                    CHECK(f.gemv(w.data() + 1, x.data() + 1, y.data() + 1, rows, cols, m, backend));
                    CHECK(y[0] == -1234);
                    if (backend == Backend::Scalar) scalar = y;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        near(y[i + 1], ref[i].sum, ref[i].tolerance());
                        near(y[i + 1], scalar[i + 1], 2 * ref[i].tolerance());
                    }
                }
            }
        }
    }
}

void check_logits(const vector<float>& input) {
    const size_t n = input.size();
    const double maximum = *std::max_element(input.begin(), input.end());
    double sum = 0;
    for (float v : input) sum += std::exp(v - maximum);
    const double ref = maximum + std::log(sum);
    for (const auto backend : backends) {
        vector<float> data(n + 1, -42);
        std::copy(input.begin(), input.end(), data.begin() + 1);
        const float lse = logsumexp_fp32(data.data() + 1, n, backend);
        near(lse, ref, 3e-6 + 1e-7 * std::abs(ref));
        CHECK(std::equal(input.begin(), input.end(), data.begin() + 1));
        softmax_fp32_inplace(data.data() + 1, n, backend);
        CHECK(data[0] == -42);
        double mass = 0;
        for (size_t i = 0; i < n; ++i) {
            const double p = std::exp(input[i] - maximum) / sum;
            CHECK(data[i + 1] >= 0 && data[i + 1] <= 1);
            near(data[i + 1], p, 4e-6 * p + 2e-45);
            mass += data[i + 1];
        }
        near(mass, 1, 4e-6);
    }
}

void softmax() {
    Samples samples;
    for (const auto n : lengths) {
        if (n == 0) continue;
        vector<float> logits(n);
        for (float& v : logits) v = samples.value() * 12;
        check_logits(logits);
        for (float& v : logits) v = samples.value() * 1000;
        logits[0] = -1000;
        logits[n - 1] = 1000;
        check_logits(logits);
    }
    check_logits({-1000, 1000, 999, 0, -1000, 998, 910, 1000, 995});
    check_logits({-inf, -1000, -1001, -1002, -inf, -1030, -1000, -1010});
    check_logits({0, -86, -87, -88, -89, -100, -103, -104, -2000});
    vector<float> peaked(4096, -17.0f);
    peaked[0] = 0;
    check_logits(peaked);
    peaked.assign(131072, -23.0f);
    peaked[0] = 0;
    check_logits(peaked);
    check_logits(vector<float>(131072, -1000));
    vector<float> large(131072);
    for (float& v : large) v = samples.value() * 10;
    check_logits(large);
    for (const auto b : backends) {
        // The smaller exponential is below half an FP32 ULP at one.
        const float narrow[]{0, -17};
        near(logsumexp_fp32(narrow, 2, b), std::log1p(std::exp(-17.0)), 1e-14);
        vector<float> dominant(33, -25);
        dominant[19] = 0;
        near(logsumexp_fp32(dominant.data(), dominant.size(), b),
             std::log1p(32 * std::exp(-25.0)), 1e-15);
        softmax_fp32_inplace(nullptr, 0, b);
        CHECK(logsumexp_fp32(nullptr, 0, b) == -inf);
        vector<float> v{5, inf, -inf, -1, 0, 2, 7, inf, 1000};
        CHECK(logsumexp_fp32(v.data(), v.size(), b) == inf);
        softmax_fp32_inplace(v.data(), v.size(), b);
        for (size_t i = 0; i < v.size(); ++i)
            CHECK(v[i] == (i == 1 || i == 7 ? 0.5f : 0.0f));
        std::fill(v.begin(), v.end(), -inf);
        CHECK(logsumexp_fp32(v.data(), v.size(), b) == -inf);
        softmax_fp32_inplace(v.data(), v.size(), b);
        for (float p : v) CHECK(p == 1.0f / 9);
        for (size_t index : {0u, 8u}) {
            v.assign(9, 1);
            v[index] = std::numeric_limits<float>::quiet_NaN();
            CHECK(std::isnan(logsumexp_fp32(v.data(), v.size(), b)));
            softmax_fp32_inplace(v.data(), v.size(), b);
            for (float p : v) CHECK(std::isnan(p));
        }
    }
}

void exponential() {
    const auto kernel = detail::kernels(Backend::AVX2).exp_array;
    constexpr size_t block = 4096;
    std::array<float, block> x{}, y{};
    double worst = 0, worst_subnormal = 0;
    size_t normal_count = 0;
    const auto check = [&] {
        kernel(x.data(), y.data(), block);
        for (size_t i = 0; i < block; ++i) {
            const double ref = std::exp(static_cast<double>(x[i]));
            CHECK(!std::isnan(y[i]) && y[i] >= 0);
            if (ref < std::numeric_limits<float>::min()) {
                const double ulps = std::abs(y[i] - ref) / std::numeric_limits<float>::denorm_min();
                worst_subnormal = std::max(worst_subnormal, ulps);
            } else if (ref > std::numeric_limits<float>::max()) {
                CHECK(y[i] == inf);
            } else {
                worst = std::max(worst, std::abs(y[i] - ref) / ref);
                ++normal_count;
            }
        }
    };
    // Uniform grid through underflow, the normal range, and overflow.
    constexpr size_t blocks = 1024;
    for (size_t b = 0; b < blocks; ++b) {
        for (size_t i = 0; i < block; ++i)
            x[i] = static_cast<float>(-104.0 + 193.0 * static_cast<double>(b * block + i)
                                             / static_cast<double>(blocks * block - 1));
        check();
    }
    // Sample neighborhoods of all range-reduction boundaries.
    for (int k = -150; k <= 128; ++k) {
        const float center = static_cast<float>((k + 0.5) * std::log(2.0));
        const u32 first = std::bit_cast<u32>(center) - 2048u;
        for (u32 i = 0; i < block; ++i) x[i] = std::bit_cast<float>(first + i);
        check();
    }
    std::cout << std::setprecision(9) << normal_count << " normal results, peak relative error "
              << worst << ", peak subnormal absolute error " << worst_subnormal << " ULP\n";
    CHECK(worst < 1e-6);
    CHECK(worst_subnormal <= 1.0);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend(Backend::AVX2) == resolve_backend());
    std::cout << "Automatic backend " << (resolve_backend() == Backend::AVX2 ? "AVX2" : "Scalar") << '\n';
    const std::string_view suite(argv[1]);
    if (suite == "conversions") conversions();
    else if (suite == "dot") dots();
    else if (suite == "gemv") gemv();
    else if (suite == "softmax") softmax();
    else if (suite == "exp") exponential();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
