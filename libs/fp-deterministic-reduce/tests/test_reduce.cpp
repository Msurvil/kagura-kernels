// SPDX-License-Identifier: MIT
#include "fp_deterministic_reduce.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace fp_reduce;

constexpr std::array workers{1u, 2u, 3u, 4u, 7u, 8u, 16u};
constexpr std::array backends{Backend::Scalar, Backend::AVX2, Backend::Auto};

auto bits(float x) { return std::bit_cast<std::uint32_t>(x); }
auto bits(double x) { return std::bit_cast<std::uint64_t>(x); }

template<class T>
void expect(T actual, T expected, int line) {
    if (bits(actual) != bits(expected)) {
        std::cerr << "Line " << line << " expected 0x" << std::hex << bits(expected)
                  << " got 0x" << bits(actual) << std::dec << '\n';
        throw std::runtime_error("bit mismatch");
    }
}

#define SAME(actual, expected) expect((actual), (expected), __LINE__)

template<class F>
void expect_invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected std::invalid_argument");
}

template<class T>
T naive(const std::vector<T>& v) {
    T result{};
    for (T a : v) {
        result += a;
    }
    return result;
}

void cancellation() {
    for (const auto backend : backends) {
        const Options options{4, backend};
        for (const auto repeats : {1, 2500}) {
            std::vector<float> v;
            std::vector<double> d;
            for (int i = 0; i < repeats; ++i) {
                v.insert(v.end(), {1e8f, 1.0f, -1e8f});
                d.insert(d.end(), {1e16, 1.0, -1e16});
                if (repeats > 1) {
                    v.push_back(1);
                    d.push_back(1);
                }
            }
            const float exact = repeats == 1 ? 1.0f : 5000.0f;
            SAME(naive(v), repeats == 1 ? 0.0f : 1.0f);
            SAME(naive(d), repeats == 1 ? 0.0 : 1.0);
            SAME(neumaier_sum_f32(v, options), exact);
            SAME(neumaier_sum_f64(d, options), static_cast<double>(exact));
            SAME(pairwise_tree_sum_f32(v, options), exact);
            SAME(deterministic_dot_f32(v, std::vector<float>(v.size(), 1), options), exact);
        }

        // Corrections must survive a lane, a horizontal merge and a tile boundary.
        for (const auto negative : {16u, 1u, 1024u}) {
            std::vector<float> x(2051);
            x[0] = 1e30f;
            x[8] = 1;
            x[negative] = -x[0];
            SAME(neumaier_sum_f32(x, options), 1.0f);
            std::vector<double> y(2051);
            y[0] = 1e100;
            y[4] = 1;
            y[negative] = -y[0];
            SAME(neumaier_sum_f64(y, options), 1.0);
        }
    }
}

// An independent reference assigns blocks round-robin, visits workers backwards
// and splits each tree recursively instead of compacting adjacent pairs.
double reference_tree(std::span<const double> values) {
    if (values.empty()) {
        return 0.0;
    }
    if (values.size() == 1) {
        return values.front();
    }
    const auto left = std::bit_floor(values.size() - 1);
    return reference_tree(values.first(left)) + reference_tree(values.subspan(left));
}

double simulate(std::span<const float> x, std::span<const float> y, unsigned partitions) {
    static_assert(block_size == 64);
    std::vector<double> blocks((x.size() + 63) / 64);
    for (std::size_t p = partitions; p > 0; --p) {
        for (std::size_t b = p - 1; b < blocks.size(); b += partitions) {
            std::array<double, 64> terms{};
            const auto length = std::min(terms.size(), x.size() - 64 * b);
            for (std::size_t j = 0; j < length; ++j) {
                const auto i = 64 * b + (length == 64 ? (j % 16) * 4 + j / 16 : j);
                terms[j] = static_cast<double>(x[i]) * (y.empty() ? 1.0 : y[i]);
            }
            blocks[b] = reference_tree(std::span{terms}.first(length));
        }
    }
    return reference_tree(blocks);
}

std::vector<float> data(std::size_t n, unsigned seed) {
    std::mt19937 random(seed);
    std::vector<float> v(n);
    for (float& a : v) {
        const auto mantissa = static_cast<int>(random() % 20001) - 10000;
        a = std::ldexp(static_cast<float>(mantissa), static_cast<int>(random() % 81) - 40);
    }
    return v;
}

void identity() {
    if (resolve_backend(Backend::Scalar) != Backend::Scalar ||
        resolve_backend(Backend::AVX2) != resolve_backend()) {
        throw std::runtime_error("inconsistent backend selection");
    }
    // With two workers the first would get three blocks. Collapsing those
    // into a worker subtotal would lose the unit before the large terms cancel.
    std::array<float, 5 * block_size> ordered{};
    ordered[0] = 1;
    ordered[2 * block_size] = 0x1p80f;
    ordered[3 * block_size] = -0x1p80f;
    // The residual of (1 + u)(1 - u) - 1 vanishes in binary32 products.
    std::array<float, block_size> a{}, b{};
    a[0] = 1.0f + 0x1p-23f;
    b[0] = 1.0f - 0x1p-23f;
    a[4] = -1;
    b[4] = 1;
    for (const auto backend : backends) {
        for (const auto w : workers) {
            SAME(pairwise_tree_sum_f32(ordered, {w, backend}), 1.0f);
            SAME(deterministic_dot_f32(a, b, {w, backend}), -0x1p-46f);
        }
    }
    for (const unsigned n : {0u, 1u, 7u, 63u, 64u, 65u, 127u, 128u, 129u,
                             1023u, 1024u, 1025u, 10000u, 17003u}) {
        // Offset the first element so that full SIMD loads can be unaligned.
        const auto storage = data(n + 1, 27);
        const auto x = std::span{storage}.subspan(1);
        const auto y = data(n, 35);
        const std::vector<double> d(x.begin(), x.end());
        const Options solo{1, Backend::Scalar};
        const auto compensated = neumaier_sum_f32(x, solo);
        const auto compensated64 = neumaier_sum_f64(d, solo);
        const auto pairwise = pairwise_tree_sum_f32(x, solo);
        const auto dot = deterministic_dot_f32(x, y, solo);
        const auto scale = reproducible_rms_norm_scale(x, 1e-5f, solo);
        if (n == 0) {
            SAME(compensated, 0.0f);
            SAME(compensated64, 0.0);
            SAME(pairwise, 0.0f);
            SAME(dot, 0.0f);
            SAME(scale, 0.0f);
        }
        for (const auto w : workers) {
            SAME(static_cast<float>(simulate(x, {}, w)), pairwise);
            SAME(static_cast<float>(simulate(x, y, w)), dot);
            if (n != 0) {
                const auto squares = simulate(x, x, w);
                SAME(static_cast<float>(1.0 / std::sqrt(squares / n + 1e-5f)), scale);
            }
            for (const auto backend : backends) {
                const Options run{w, backend};
                SAME(neumaier_sum_f32(x, run), compensated);
                SAME(neumaier_sum_f64(d, run), compensated64);
                SAME(pairwise_tree_sum_f32(x, run), pairwise);
                SAME(deterministic_dot_f32(x, y, run), dot);
                SAME(reproducible_rms_norm_scale(x, 1e-5f, run), scale);
            }
        }
    }
}

void special_values() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr double inf64 = std::numeric_limits<double>::infinity();
    constexpr float nan = std::bit_cast<float>(0xffc01234u);
    constexpr double nan64 = std::bit_cast<double>(std::uint64_t{0xfff8000000001234ULL});
    constexpr float invalid = std::numeric_limits<float>::quiet_NaN();
    for (const auto backend : backends) {
        const Options run{3, backend};
        std::vector<float> x(2051, -0.0f);
        std::vector<double> d(2051, -0.0);
        std::vector<float> y(x.size(), 1.0f);
        const auto check = [&](float expected, double expected64) {
            SAME(pairwise_tree_sum_f32(x, run), expected);
            SAME(neumaier_sum_f32(x, run), expected);
            SAME(neumaier_sum_f64(d, run), expected64);
            SAME(deterministic_dot_f32(x, y, run), expected);
        };
        check(-0.0f, -0.0);
        SAME(reproducible_rms_norm_scale(x, 0, run), inf);
        x.back() = 0.0f;
        d.back() = 0.0;
        check(0.0f, 0.0);
        x[0] = std::numeric_limits<float>::denorm_min();
        d[0] = std::numeric_limits<double>::denorm_min();
        check(x[0], d[0]);
        x[0] = -inf;
        d[0] = -inf64;
        check(-inf, -inf64);
        SAME(reproducible_rms_norm_scale(x, 1e-5f, run), 0.0f);
        x[0] = inf;
        d[0] = inf64;
        check(inf, inf64);
        y[0] = 0;
        SAME(deterministic_dot_f32(x, y, run), invalid);
        y[0] = 1;
        x.back() = -inf;
        d.back() = -inf64;
        check(invalid, std::numeric_limits<double>::quiet_NaN());
        x[10] = nan;
        x[1024] = invalid;
        d[10] = nan64;
        d[1024] = std::numeric_limits<double>::quiet_NaN();
        check(nan, nan64);
        SAME(reproducible_rms_norm_scale(x, 0, run), nan);
        y[2] = std::bit_cast<float>(0x7fc0abcdU);
        SAME(deterministic_dot_f32(x, y, run), y[2]);

        constexpr float max = std::numeric_limits<float>::max();
        constexpr double max64 = std::numeric_limits<double>::max();
        SAME(neumaier_sum_f32(std::array{max, max, -max}, run), max);
        SAME(neumaier_sum_f64(std::array{max64, max64, -max64}, run), max64);
        SAME(neumaier_sum_f32(std::array{max, max}, run), inf);
        SAME(neumaier_sum_f64(std::array{max64, max64}, run), inf64);
        SAME(deterministic_dot_f32(std::array{max, max}, std::array{max, -max}, run), 0.0f);
        SAME(reproducible_rms_norm_scale(std::array{max}, 0, run), 1.0f / max);
    }
    expect_invalid([] { (void)deterministic_dot_f32(std::array{1.0f}, {}); });
    expect_invalid([] { (void)reproducible_rms_norm_scale({}, -1.0f); });
    expect_invalid([] { (void)reproducible_rms_norm_scale({}, invalid); });
}

void inference() {
    constexpr std::size_t width = 1027;
    const auto batch = data(5 * width, 6);
    const auto weights = data(width, 7);
    const auto logit = [&](std::size_t index, Options run) {
        const auto row = std::span{batch}.subspan(index * width, width);
        const float scale = reproducible_rms_norm_scale(row, 1e-5f, run);
        std::vector<float> normalized(width);
        std::transform(row.begin(), row.end(), normalized.begin(), [=](float a) {
            return a * scale;
        });
        return deterministic_dot_f32(normalized, weights, run);
    };
    std::array<float, 5> solo{};
    for (std::size_t i = 0; i < solo.size(); ++i) {
        solo[i] = logit(i, {1, Backend::Scalar});
    }
    for (const auto i : {4u, 0u, 3u, 1u, 2u}) {
        SAME(logit(i, {i + 1, Backend::Auto}), solo[i]);
    }
    SAME(reproducible_rms_norm_scale(std::array{3.0f, 4.0f}, 0.0f),
         static_cast<float>(1.0 / std::sqrt(12.5)));
    SAME(deterministic_dot_f32(std::array{1.5f, 3.0f}, std::array{-2.0f, 4.0f}), 9.0f);
}

}  // namespace

int main(int argc, char** argv) {
    std::cout << "Runtime backend " << (resolve_backend() == Backend::AVX2 ? "AVX2/FMA" : "Scalar")
              << '\n';
    try {
        const std::string_view suite = argc == 1 ? "all" : argv[1];
        if (suite == "all") {
            cancellation();
            identity();
            special_values();
            inference();
        } else if (suite == "cancellation") {
            cancellation();
        } else if (suite == "identity") {
            identity();
        } else if (suite == "special") {
            special_values();
        } else if (suite == "inference") {
            inference();
        } else {
            throw std::invalid_argument("unknown test suite");
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
