// SPDX-License-Identifier: MIT
#include "data.hpp"
#include "../src/math.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <string_view>

namespace {

using namespace wkv;
using sample::Data;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

constexpr auto ok = Status::success;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

static_assert(tables.values[0x7e] == 448.0f && tables.values[0xfe] == -448.0f);
static_assert(tables.values[1] == 0x1p-9f && tables.scales[127] == 1.0f);
static_assert(std::bit_cast<std::uint32_t>(tables.values[128]) == 0x80000000u);
static_assert(std::bit_cast<std::uint32_t>(tables.scales[0]) == 0x00400000u);

bool same(float x, float y) {
    return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
}

double mathematical_value(int code) {
    if ((code & 127) == 127) return nan_value;
    const int e = (code & 127) / 8;
    const double frac = (code & 7) / 8.0;
    const double mag = e == 0 ? frac / 64 : (1.0 + frac) * std::exp2(e - 7);
    return code >= 128 ? -mag : mag;
}

void test_e4m3fn() {
    for (int i = 0; i < 256; ++i) {
        const auto v = tables.values[i];
        if ((i & 127) == 127) CHECK(std::isnan(v));
        else CHECK(same(v, static_cast<float>(mathematical_value(i))));
    }
}

void test_e8m0() {
    for (int i = 0; i < 255; ++i) CHECK(same(tables.scales[i], std::ldexp(1.0f, i - 127)));
    CHECK(std::isnan(tables.scales[255]));
}

void test_mixed_formats() {
    for (int c = 0; c < 256; ++c) {
        for (int s = 0; s < 256; ++s) {
            const auto v = tables.values[c] * tables.scales[s];
            if (s == 255 || (c & 127) == 127) CHECK(std::isnan(v));
            else CHECK(same(v, static_cast<float>(std::ldexp(mathematical_value(c), s - 127))));
        }
    }
}

void test_validation() {
    Data d(2);
    const auto good = d.view(1);
    CHECK(validate(good) == ok);
    for (int count : {-1, 0, 9, std::numeric_limits<int>::max()}) {
        auto r = good;
        r.tokens = count;
        CHECK(fused(r) == Status::invalid_tokens);
        CHECK(reference(r) == Status::invalid_tokens);
        CHECK(separate(r, {}) == Status::invalid_tokens);
    }
    for (float eps : {0.0f, -1.0f, nan_value, inf, -inf}) {
        auto r = good;
        r.epsilon = eps;
        CHECK(fused(r) == Status::invalid_epsilon);
    }
    for (int which = 0; which < 6; ++which) {
        auto r = good;
        switch (which) {
        case 0: r.weights.codes = r.weights.codes.subspan(1); break;
        case 1: r.weights.scales = r.weights.scales.subspan(1); break;
        case 2: r.input = {}; break;
        case 3: r.gate = r.gate.subspan(1); break;
        case 4: r.residual = r.residual.subspan(1); break;
        case 5: r.output = r.output.subspan(1); break;
        }
        CHECK(fused(r) == Status::invalid_buffer);
    }
    auto r = good;
    r.output = std::span(d.residual).subspan(1, hidden_size);
    CHECK(fused(r) == Status::overlap);
    r.output = std::span(d.residual).subspan(hidden_size);
    CHECK(validate(r) == ok);  // Adjacent ranges do not overlap.
    r.output = d.gate;
    CHECK(reference(r) == Status::overlap);
    CHECK(separate(good, {}) == Status::invalid_buffer);
    std::vector<float> scratch(weight_count, 7.0f);
    r.output = std::span(scratch).last(hidden_size);
    CHECK(separate(r, scratch) == Status::overlap);
    CHECK(scratch.back() == 7.0f);
    CHECK(std::all_of(d.output.begin(), d.output.end(), [](float y) { return y == 0.0f; }));
}

void test_sigmoid() {
    CHECK(detail::sigmoid(inf) == 1 && detail::sigmoid(-inf) == 0);
    CHECK(detail::sigmoid(-0.0f) == 0.5f && std::isnan(detail::sigmoid(nan_value)));
    float prev = 0;
    for (int i = -104 * 1024; i <= 104 * 1024; ++i) {
        const float x = static_cast<float>(i) / 1024;
        const float actual = detail::sigmoid(x);
        const float expected = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
        const auto distance = std::bit_cast<int>(actual) - std::bit_cast<int>(expected);
        CHECK(std::abs(distance) <= 3);
        CHECK(actual >= prev && actual <= 1);
        prev = actual;
    }
}

void test_rms_blend() {
    Data d(2);
    std::fill(d.scales.begin(), d.scales.end(), 127);
    std::fill(d.residual.begin(), d.residual.end(), 6.0f);
    d.input[0] = 3.0f;
    for (int h = 0; h < hidden_size; ++h) d.codes[h * input_size] = 0x38;
    d.gate[0] = inf;
    d.gate[1] = -inf;
    auto r = d.view(2);
    r.epsilon = 7;
    CHECK(fused(r) == ok);
    CHECK(d.output[0] == 0.75f);
    CHECK(d.output[1] == 6.0f);
    CHECK(d.output[hidden_size - 1] == 3.375f);
    for (int i = hidden_size; i < 2 * hidden_size; ++i) CHECK(d.output[i] == 3.0f);
}

void test_pack_boundaries() {
    Data d(1);
    constexpr int positions[] = {0, 15, 16, 31, 32, 511, 512, 1023, 1024, 1279};
    std::fill(d.gate.begin(), d.gate.end(), inf);
    const auto r = d.view(1);
    double squares = 0;
    std::array<float, hidden_size> expected{};
    for (int i : positions) {
        const int h = i == 1279 ? hidden_size - 1 : i;
        const int k = h * input_size + i;
        d.codes[k] = (i & 1) ? 0xb8 : 0x38;
        d.scales[k / 32] = static_cast<std::uint8_t>(126 + i % 3);
        d.input[i] = 2.0f;
        expected[h] = std::ldexp((i & 1) ? -1.0f : 1.0f, i % 3);
        squares += expected[h] * expected[h];
    }
    CHECK(fused(r) == ok);
    const double inv = 1.0 / std::sqrt(squares / hidden_size + r.epsilon);
    for (int i = 0; i < hidden_size; ++i)
        CHECK(std::abs(d.output[i] - expected[i] * inv) < 1e-5);
}

void test_special_values() {
    Data d(1);
    auto r = d.view(1);
    d.residual[1] = 2.0f;
    d.gate[0] = nan_value;
    d.input.back() = 1;
    d.codes.back() = 0x38;
    CHECK(fused(r) == ok);
    CHECK(same(d.output[0], std::bit_cast<float>(0x7fc00000u)));
    CHECK(d.output[1] == 1.0f);
    CHECK(d.output.back() > 0 && std::isfinite(d.output.back()));  // scale 0
    d.gate[0] = 0;
    d.scales.back() = 254;
    d.codes.back() = 126;  // weight overflow, infinite row norm
    CHECK(fused(r) == ok);
    CHECK(std::isnan(d.output.back()) && d.output[1] == 1.0f);
    for (int i = 0; i < 3; ++i) {
        d.scales.back() = i == 0 ? 255 : 127;
        d.codes.back() = i == 0 ? 0 : i == 1 ? 127 : 255;
        CHECK(fused(r) == ok);
        for (float y : d.output) CHECK(same(y, std::bit_cast<float>(0x7fc00000u)));
    }
}

void test_double_accuracy() {
    Data d(1);
    d.generate(315);
    const auto r = d.view(1);
    CHECK(reference(r) == ok);
    std::vector<double> y(hidden_size);
    double ss = 0;
    for (int h = 0; h < hidden_size; ++h) {
        for (int i = 0; i < input_size; ++i) {
            const int k = h * input_size + i;
            const double weight = std::ldexp(mathematical_value(d.codes[k]), d.scales[k / 32] - 127);
            y[h] += weight * d.input[i];
        }
        ss += y[h] * y[h];
    }
    const double inv = 1.0 / std::sqrt(ss / hidden_size + r.epsilon);
    for (int i = 0; i < hidden_size; ++i) {
        const double g = 1.0 / (1.0 + std::exp(-static_cast<double>(d.gate[i])));
        const double expected = g * y[i] * inv + (1.0 - g) * d.residual[i];
        CHECK(std::abs(d.output[i] - expected) < 3e-6);
    }
}

void test_exact_parity() {
    Data d;
    d.generate();
    std::vector<float> expanded(weight_count);
    std::vector<float> results(d.output.size() + 1);
    for (int m = 1; m <= max_tokens; ++m) {
        auto r = d.view(m);
        r.epsilon = m % 2 ? default_epsilon : 0.25f;
        CHECK(reference(r) == ok);
        auto expected = r.output;
        r.output = std::span(results).first(expected.size());
        for (bool split : {false, true}) {
            std::fill(results.begin(), results.end(), nan_value);
            CHECK((split ? separate(r, expanded) : fused(r)) == ok);
            sample::exact(r.output, expected);
            CHECK(std::isnan(results[expected.size()]));
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "e4m3fn") test_e4m3fn();
    else if (name == "e8m0") test_e8m0();
    else if (name == "mixed_formats") test_mixed_formats();
    else if (name == "validation") test_validation();
    else if (name == "sigmoid") test_sigmoid();
    else if (name == "rms_blend") test_rms_blend();
    else if (name == "pack_boundaries") test_pack_boundaries();
    else if (name == "special_values") test_special_values();
    else if (name == "double_accuracy") test_double_accuracy();
    else if (name == "exact_parity") test_exact_parity();
    else return 2;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Test failed: %s\n", e.what());
    return 1;
}
