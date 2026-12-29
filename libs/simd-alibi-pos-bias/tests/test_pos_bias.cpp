// SPDX-License-Identifier: MIT
#include "simd_alibi_pos_bias.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

namespace {
std::size_t allocations = 0;
}

// The allocation suite takes a snapshot immediately around calls with stack buffers.
void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {
using namespace pos_bias;
using std::int32_t;
using std::size_t;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #condition); \
    std::exit(1); \
} } while (false)

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr size_t max_size = std::numeric_limits<size_t>::max();
constexpr int32_t imin = std::numeric_limits<int32_t>::min();
constexpr int32_t imax = std::numeric_limits<int32_t>::max();

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void slopes_test() {
    // Reference rows for 8 and 16 heads are subsamples of the 32-head table.
    constexpr float table[] = {
        0.8408964153f, 0.7071067812f, 0.5946035575f, 0.5f,
        0.4204482076f, 0.3535533906f, 0.2973017788f, 0.25f,
        0.2102241038f, 0.1767766953f, 0.1486508894f, 0.125f,
        0.1051120519f, 0.08838834765f, 0.07432544469f, 0.0625f,
        0.05255602595f, 0.04419417382f, 0.03716272234f, 0.03125f,
        0.02627801298f, 0.02209708691f, 0.01858136117f, 0.015625f,
        0.01313900649f, 0.01104854346f, 0.009290680586f, 0.0078125f,
        0.006569503244f, 0.005524271728f, 0.004645340293f, 0.00390625f
    };
    constexpr float extra40[] = {
        0.9170040432f, 0.7711054127f, 0.6484197773f, 0.5452538663f,
        0.4585020216f, 0.3855527064f, 0.3242098887f, 0.2726269332f
    };
    alibi_slopes(0, nullptr);
    for (size_t count : {1u, 8u, 12u, 16u, 20u, 32u, 40u}) {
        std::array<float, 41> slopes{};
        alibi_slopes(count, slopes.data());
        const size_t base = count >= 32 ? 32 : count >= 16 ? 16 : count >= 8 ? 8 : 1;
        for (size_t i = 0; i < base; ++i)
            CHECK(slopes[i] == table[(i + 1) * (32 / base) - 1]);
        for (size_t i = 0; i < count - base; ++i) {
            const float extra = base == 32 ? extra40[i] : table[(2 * i + 1) * (16 / base) - 1];
            CHECK(slopes[base + i] == extra);
        }
        CHECK(slopes[count] == 0);
    }
}

// Independent reference using wider intermediates and signed relative keys.
int32_t bucket_reference(std::int64_t rel, bool bidi, int32_t count, int32_t limit) {
    const int32_t side = bidi ? count / 2 : count;
    const int32_t offset = bidi && rel > 0 ? side : 0;
    const auto d = bidi ? std::abs(rel) : std::max<std::int64_t>(-rel, 0);
    const int32_t exact = side / 2;
    if (d < exact) return offset + static_cast<int32_t>(d);
    if (d >= limit) return offset + side - 1;
    const auto fraction = std::log(static_cast<long double>(d) / exact)
                        / std::log(static_cast<long double>(limit) / exact);
    return offset + exact + static_cast<int32_t>(fraction * (side - exact));
}

void buckets_test() {
    const auto check_lanes = [](const int32_t* rel, bool bidi, int32_t count, int32_t limit) {
        int32_t scalar[8]{}, result[10]{};
        t5_relative_position_bucket8(rel, scalar, bidi, count, limit, Backend::Scalar);
        t5_relative_position_bucket8(rel, result + 1, bidi, count, limit, Backend::AVX2);
        CHECK(result[0] == 0 && result[9] == 0);
        for (int i = 0; i < 8; ++i) {
            const auto expected = bucket_reference(rel[i], bidi, count, limit);
            CHECK(t5_relative_position_bucket(rel[i], bidi, count, limit) == expected);
            CHECK(scalar[i] == expected);
            CHECK(result[i + 1] == expected);
        }
    };
    for (bool bidi : {false, true}) {
        for (int32_t d = 0; d <= 10000; d += 4) {
            const int32_t input[] = {0, d, -d, d+1, -d-1, d+2, -d-2, d+3, -d-3};
            check_lanes(input + 1, bidi, 32, 128);
        }
        const int32_t extremes[] = {imin, imax, -1, 0, 1, -127, 128, -129};
        check_lanes(extremes, bidi, 32, 128);
        check_lanes(extremes, bidi, 513, imax);
        for (int32_t d = 0; d < 600; d += 4) {
            const int32_t input[] = {d, -d, d+1, -d-1, d+2, -d-2, d+3, -d-3};
            check_lanes(input, bidi, 19, 37);
            check_lanes(input, bidi, 64, 33); // multiple log thresholds in one step
            check_lanes(input, bidi, 512, 515);
        }
    }
    CHECK(t5_relative_position_bucket(16, true) == 26);
    CHECK(t5_relative_position_bucket(-32, true) == 12);
    CHECK(t5_relative_position_bucket(10, false) == 0);
    // Five logarithmic intervals starting at 4 and doubling at each step.
    // Check exact integer boundaries independently of any log implementation.
    const int32_t transitions[] = {-7, -8, -15, -16, -31, -32, -63, -64};
    const int32_t expected[] = {4, 5, 5, 6, 6, 7, 7, 8};
    int32_t actual[8]{};
    t5_relative_position_bucket8(transitions, actual, false, 9, 128);
    for (int i = 0; i < 8; ++i) {
        CHECK(t5_relative_position_bucket(transitions[i], false, 9, 128) == expected[i]);
        CHECK(actual[i] == expected[i]);
    }
    CHECK(t5_relative_position_bucket(-3999, false, 8, 40000) == 6);
    CHECK(t5_relative_position_bucket(-4000, false, 8, 40000) == 7);
    CHECK(t5_relative_position_bucket(10, true, 3) == -1);
    CHECK(t5_relative_position_bucket(10, false, 32, 16) == -1);
    int32_t invalid[8]{};
    t5_relative_position_bucket8(invalid, invalid, true, 0);
    for (auto id : invalid) CHECK(id == -1);
}

float input_value(size_t i) {
    const int x = static_cast<int>((i * 7919 + 101) % 65521);
    return static_cast<float>(x - 32760) * 0.00037f;
}

void check_rows(bool use_t5, bool bidi, size_t length, size_t query, size_t window,
                float cap, int32_t buckets = 32, int32_t limit = 128) {
    constexpr size_t heads = 5;
    const size_t stride = static_cast<size_t>(buckets);
    std::array<float, heads> slopes{};
    alibi_slopes(heads, slopes.data());
    std::vector<float> weights(heads * stride);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = input_value(i + 900);
    std::vector<float> scalar(heads * length + 2);
    for (size_t i = 0; i < scalar.size(); ++i) scalar[i] = input_value(i);
    auto simd = scalar;
    const auto run = [&](float* scores, Backend backend) {
        if (use_t5)
            apply_t5_bias_f32(scores, heads, query, length, weights.data(), bidi, buckets,
                              limit, window, cap, backend);
        else
            apply_alibi_causal_f32(scores, heads, query, length, slopes.data(), window, cap, backend);
    };
    run(scalar.data() + 1, Backend::Scalar);
    run(simd.data() + 1, Backend::AVX2);
    CHECK(scalar.front() == input_value(0) && scalar.back() == input_value(scalar.size() - 1));
    CHECK(simd.front() == scalar.front() && simd.back() == scalar.back());
    for (size_t h = 0; h < heads; ++h) {
        for (size_t k = 0; k < length; ++k) {
            const size_t i = 1 + h * length + k;
            const size_t d = k > query ? k - query : query - k;
            if ((!bidi && k > query) || (window && d >= window)) {
                CHECK(scalar[i] == -inf && simd[i] == -inf);
                continue;
            }
            float expected = input_value(i);
            if (use_t5) {
                const auto distance = static_cast<std::int64_t>(std::min(d, static_cast<size_t>(imax)));
                const int32_t id = bucket_reference(k > query ? distance : -distance, bidi, buckets, limit);
                expected += weights[h * stride + static_cast<size_t>(id)];
            } else {
                expected = std::fma(-slopes[h], static_cast<float>(d), expected);
            }
            if (cap > 0)
                expected = static_cast<float>(cap * std::tanh(static_cast<double>(expected) / cap));
            CHECK(same(expected, scalar[i]));
            if (cap > 0) CHECK(std::abs(expected - simd[i]) < 1e-6f);
            else CHECK(same(expected, simd[i]));
        }
    }
}

void rows_test(bool t5) {
    apply_alibi_causal_f32(nullptr, 0, 8, 17, nullptr);
    apply_t5_bias_f32(nullptr, 3, 8, 0, nullptr);
    float untouched = 42;
    apply_t5_bias_f32(&untouched, 1, 0, 1, nullptr, true, 2);
    CHECK(untouched == 42);
    for (bool bidi : {false, true}) {
        if (bidi && !t5) continue;
        for (size_t n : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 63u, 256u, 513u}) {
            for (size_t q : std::array<size_t, 6>{0, n / 2, n - 1, n + 3, 16777233, max_size}) {
                for (size_t window : std::array<size_t, 7>{0, 1, 7, 8, 9, n, max_size})
                    check_rows(t5, bidi, n, q, window, 0);
            }
        }
        check_rows(t5, bidi, 10003, 9754, 0, 0);
        if (t5) {
            check_rows(true, bidi, 778, 500, 0, 0, 19, 37);
            check_rows(true, bidi, 778, 501, 0, 0, 512, 515);
            check_rows(true, bidi, 259, static_cast<size_t>(imax) + 3, 0, 0, 32, imax);
        }
    }
}

void softcap_test() {
    for (float cap : {0.125f, 1.0f, 3.75f, 10.0f, 30.0f, 50.0f}) {
        check_rows(false, false, 1041, 975, 770, cap);
        check_rows(true, false, 1041, 975, 770, cap);
        check_rows(true, true, 1041, 792, 413, cap);
    }
    constexpr size_t n = 65537;
    const float slope = 0.0f;
    std::vector<float> scores(n);
    double max_abs = 0, max_float = 0;
    for (float cap : {0.01f, 0.125f, 1.0f, 3.75f, 10.0f, 30.0f, 50.0f, 100.0f}) {
        // Cover the entire unsaturated interval, small arguments and saturation.
        const auto input = [cap](size_t i) {
            return cap * (static_cast<float>(i) - 32768.0f) / 1024.0f;
        };
        for (size_t i = 0; i < n; ++i) scores[i] = input(i);
        apply_alibi_causal_f32(scores.data(), 1, n - 1, n, &slope, 0, cap);
        for (size_t i = 0; i < n; ++i) {
            const double ref = cap * std::tanh(static_cast<double>(input(i)) / cap);
            CHECK(std::isfinite(scores[i]) && std::abs(scores[i]) <= cap);
            if (cap <= 30) max_abs = std::max(max_abs, std::abs(scores[i] - ref));
            max_float = std::max(max_float, std::abs(static_cast<double>(scores[i]) -
                                                     static_cast<float>(ref)));
        }
    }
    std::printf("Max absolute error (caps <= 30) %.10g, vs rounded f32 (all caps) %.10g\n",
                max_abs, max_float);
    CHECK(max_abs < 1e-6 && max_float < 1e-6);
    float special[] = {inf, -inf, std::numeric_limits<float>::quiet_NaN(), 0, 1, -1, 1e30f, -1e30f};
    apply_alibi_causal_f32(special, 1, 7, 8, &slope, 0, 4);
    CHECK(special[0] == 4 && special[1] == -4 && std::isnan(special[2]));
    CHECK(special[3] == 0 && special[6] == 4 && special[7] == -4);
}

void allocations_test() {
    float scores[2 * 513]{}, slopes[2]{}, weights[2 * 64]{};
    int32_t lanes[8]{};
    const auto before = allocations;
    alibi_slopes(2, slopes);
    for (Backend backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        apply_alibi_causal_f32(scores, 2, 491, 513, slopes, 329, 5, backend);
        t5_relative_position_bucket8(lanes, lanes, false, 32, 128, backend);
        apply_t5_bias_f32(scores, 2, 384, 513, weights, true, 32, 128, 0, 3, backend);
        apply_t5_bias_f32(scores, 2, 384, 513, weights, false, 64, 512, 0, 0, backend);
    }
    CHECK(before == allocations);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view suite(argv[1]);
    if (suite == "slopes") slopes_test();
    else if (suite == "alibi") rows_test(false);
    else if (suite == "buckets") buckets_test();
    else if (suite == "t5") rows_test(true);
    else if (suite == "softcap") softcap_test();
    else if (suite == "allocations") allocations_test();
    else return 2;
    std::printf("Passed %s (AVX2/FMA %s)\n", argv[1], pos_bias::avx2_available() ? "on" : "off");
}
