// SPDX-License-Identifier: MIT
#include "q15_dsp.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace q15_dsp;
using Samples = std::vector<q15_t>;
using Input = std::span<const q15_t>;
using Output = std::span<q15_t>;
constexpr q15_t lo = INT16_MIN, hi = INT16_MAX;
constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::Auto};

#define CHECK(expression) do { if (!(expression)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " #expression); } while (false)

template<class F>
void invalid(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

// Independent integer oracle, using absolute magnitudes and division.
std::int64_t nearest(std::int64_t x, std::int64_t scale) {
    const auto magnitude = (std::abs(x) + scale / 2) / scale;
    return x < 0 ? -magnitude : magnitude;
}

q15_t clamp15(std::int64_t x) {
    return static_cast<q15_t>(std::clamp<std::int64_t>(x, lo, hi));
}

q15_t quantize(double value) {
    return clamp15(std::llround(value * 32768.0));
}

Samples noise(std::size_t n, std::uint32_t seed) {
    std::mt19937 generator(seed);
    Samples result(n);
    for (auto& x : result) x = static_cast<q15_t>(generator() & 0xffffu);
    return result;
}

void arithmetic() {
    static_assert(q15_mul_round(lo, lo) == hi);
    static_assert(q15_mul_round(-1, 16384) == -1 && q15_mul_round(1, 16384) == 1);
    static_assert(q15_mac(lo, lo, lo) == 0);
    static_assert(q15_mac(1, -1, 16384) == 1);
    static_assert(q31_mul(INT32_MIN, INT32_MIN) == INT32_MAX);
    static_assert(q15_add(hi, hi) == hi && q15_sub(lo, hi) == lo);

    constexpr q15_t edges[]{lo, -32767, -24576, -16385, -16384, -16383, -2, -1, 0, 1,
                            2, 16383, 16384, 16385, 24576, 32766, hi};
    for (int i = lo; i <= hi; ++i) {
        const auto x = static_cast<q15_t>(i);
        CHECK(q15_to_fp32(x) == static_cast<float>(i) / 32768.0f);
        CHECK(fp32_to_q15(q15_to_fp32(x)) == x);
        const float tie = (static_cast<float>(i) + 0.5f) / 32768.0f;
        CHECK(fp32_to_q15(tie) == clamp15(i + (i >= 0)));
        CHECK(fp32_to_q15(std::nextafter(tie, -1.0f)) == x);
        CHECK(fp32_to_q15(std::nextafter(tie, 1.0f)) == clamp15(i + 1));
        for (const auto y : edges) {
            const auto product = static_cast<std::int64_t>(x) * y;
            CHECK(q15_add(x, y) == clamp15(i + y));
            CHECK(q15_sub(x, y) == clamp15(i - y));
            CHECK(q15_mul_round(x, y) == clamp15(nearest(product, 32768)));
            for (const auto acc : edges) {
                CHECK(q15_mac(acc, x, y) == clamp15(nearest(acc * 32768LL + product, 32768)));
            }
        }
    }
    CHECK(fp32_to_q15(std::numeric_limits<float>::quiet_NaN()) == 0);
    CHECK(fp32_to_q15(std::numeric_limits<float>::infinity()) == hi);
    CHECK(fp32_to_q15(-std::numeric_limits<float>::infinity()) == lo);
    CHECK(fp32_to_q15(1.0f) == hi && fp32_to_q15(-1.0f) == lo);
    CHECK(fp32_to_q15(-0.0f) == 0 && fp32_to_q15(std::numeric_limits<float>::max()) == hi);

    const auto check_q31 = [](q31_t x, q31_t y) {
        const auto ref = nearest(static_cast<std::int64_t>(x) * y, 2147483648LL);
        CHECK(q31_mul(x, y) == std::clamp<std::int64_t>(ref, INT32_MIN, INT32_MAX));
    };
    constexpr q31_t limits[]{INT32_MIN, INT32_MIN + 1, -1073741825, -1073741824, -1073741823,
                             -2, -1, 0, 1, 2, 1073741823, 1073741824, 1073741825, INT32_MAX};
    for (const auto x : limits) for (const auto y : limits) check_q31(x, y);
    std::mt19937 generator(876);
    for (int i = 0; i < 100000; ++i) {
        const auto x = static_cast<q31_t>(generator());
        check_q31(x, static_cast<q31_t>(generator()));
    }
}

void trig() {
    CHECK(q15_sin(0) == 0 && q15_cos(0) == hi);
    CHECK(q15_sin(16384) == hi && q15_cos(16384) == 0);
    CHECK(q15_sin(32768) == 0 && q15_cos(32768) == lo);
    CHECK(q15_sin(49152) == lo && q15_cos(49152) == 0);
    double max_sin = 0.0, max_cos = 0.0;
    for (unsigned i = 0; i < 65536; ++i) {
        const auto phase = static_cast<std::uint16_t>(i);
        const double angle = i * (2.0 * std::numbers::pi / 65536.0);
        const auto s = q15_sin(phase);
        const auto c = q15_cos(phase);
        max_sin = std::max(max_sin, std::abs(s - 32768.0 * std::sin(angle)));
        max_cos = std::max(max_cos, std::abs(c - 32768.0 * std::cos(angle)));
        CHECK(c == q15_sin(static_cast<std::uint16_t>(i + 16384)));
        CHECK(std::abs(s - quantize(std::sin(angle))) <= 1);
        CHECK(std::abs(c - quantize(std::cos(angle))) <= 1);
    }
    std::cout << "Peak error over 65536 phases in LSB: sin " << max_sin << ", cos " << max_cos << '\n';
    CHECK(max_sin <= 2 && max_cos <= 2);
}

std::int64_t reference_dot(Input a, Input b) {
    std::int64_t sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += static_cast<std::int64_t>(a[i]) * b[i];
    return sum;
}

void dot() {
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend() == resolve_backend(Backend::AVX2));
    CHECK(resolve_backend() != Backend::Auto);
    CHECK(dot_q15_q15({}, {}) == 0);
    const auto check_dot = [](Input a, Input b) {
        const auto ref = reference_dot(a, b);
        for (auto backend : backends) CHECK(dot_q15_q15(a, b, backend) == ref);
    };
    auto a = noise(65540, 7);
    auto b = noise(65540, 63);
    const Samples mins(a.size(), lo);
    const Samples maxes(a.size(), hi);
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (i % 9 < 3) a[i] = b[i] = lo;
    }
    const auto check_length = [&](std::size_t n) {
        check_dot(Input(a).subspan(1, n), Input(b).subspan(1, n));
        // Place the final sample at the allocation boundary for ASan.
        check_dot(Input(a).last(n), Input(b).last(n));
        check_dot(Input(mins).first(n), Input(mins).first(n));
        check_dot(Input(mins).first(n), Input(maxes).first(n));
    };
    for (std::size_t n = 0; n <= 257; ++n) check_length(n);
    for (const auto n : {511u, 512u, 513u, 4097u, 65537u}) check_length(n);
    invalid([&] { (void)dot_q15_q15(a, {}); });

    const auto signal = Input(a).subspan(3, 519);
    for (const auto n : {1u, 7u, 8u, 15u, 16u, 17u, 63u, 127u, 256u, 519u}) {
        const auto pattern = Input(b).subspan(1, n);
        for (auto backend : backends) {
            std::vector<std::int64_t> out(signal.size() - n + 1);
            cross_correlate_q15(signal, pattern, out, backend);
            for (std::size_t i = 0; i < out.size(); ++i) {
                CHECK(out[i] == reference_dot(signal.subspan(i, n), pattern));
            }
        }
    }
    invalid([&] { cross_correlate_q15(a, {}, {}); });
    invalid([&] { cross_correlate_q15(signal, a, {}); });
    invalid([&] { cross_correlate_q15(signal, signal, {}); });
}

template<class Filter>
void stream_in_place(Samples& data, Filter filter) {
    constexpr std::size_t sizes[]{1, 7, 8, 15, 16, 17, 31, 32, 57, 129, 198, 5, 255, 531};
    std::size_t pos = 0, call = 0;
    filter(Output{});
    while (pos < data.size()) {
        const auto n = std::min(sizes[call++ % std::size(sizes)], data.size() - pos);
        filter(Output(data).subspan(pos, n));
        pos += n;
    }
}

Samples fir_reference(Input taps, Input x) {
    Samples y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        double acc = 0;
        for (std::size_t k = 0; k < std::min(i + 1, taps.size()); ++k) {
            acc += (taps[k] / 32768.0) * (x[i - k] / 32768.0);
        }
        y[i] = quantize(acc);
    }
    return y;
}

void check_fir(Input taps, const Samples& input) {
    const auto ref = fir_reference(taps, input);
    for (auto backend : backends) {
        FirState state(taps);
        Samples y(input.size());
        fir_filter_q15(state, input, y, backend);
        CHECK(y == ref);
        state.reset();
        y = input;
        stream_in_place(y, [&](Output part) { fir_filter_q15(state, part, part, backend); });
        CHECK(y == ref);
    }
}

void fir() {
    auto x = noise(547, 10);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (i % 13 < 4) x[i] = lo;
    }
    for (std::size_t n = 1; n <= FirState::max_taps; ++n) {
        auto taps = noise(n, static_cast<std::uint32_t>(n));
        check_fir(taps, x);
        // Force the packed output path for every tap count, including odd counts.
        for (auto& tap : taps) tap = static_cast<q15_t>(tap / static_cast<int>(n));
        check_fir(taps, x);
    }
    const Samples ones(1547, 1);
    check_fir(Samples{16384, -16384, -16384}, ones);
    check_fir(Samples{-16384}, ones);
    check_fir(Samples{lo, -32767}, x); // Last safe 32-bit norm.
    check_fir(Samples{lo, lo}, x);
    check_fir(Samples(256, lo), Samples(1025, lo));
    check_fir(Samples(255, hi), Samples(1025, lo));
    Samples mixed(256, lo);
    std::fill_n(mixed.begin(), 128, hi);
    check_fir(mixed, Samples(2051, lo)); // Large partial sums cancel to an unsaturated value.

    // A backend switch between calls must preserve the same stream history.
    const Samples short_taps{8192, 4096, -16384, 2, -1, 512, -91, 700, -81};
    const auto expected = fir_reference(short_taps, x);
    FirState switched(short_taps);
    auto y = x;
    for (std::size_t i = 0; i < 511; ++i) {
        auto sample = Output(y).subspan(i, 1);
        fir_filter_q15(switched, sample, sample, Backend::Scalar);
    }
    auto rest = Output(y).subspan(511);
    fir_filter_q15(switched, rest, rest, Backend::AVX2);
    CHECK(y == expected);

    Samples impulse(1103);
    impulse[0] = hi;
    const Samples step(1103, 17553);
    for (auto n : {8u, 17u, 32u, 127u, 128u, 256u}) {
        auto taps = noise(n, 9827);
        for (auto& t : taps) t = static_cast<q15_t>(t / 16);
        check_fir(taps, impulse);
        check_fir(taps, step);
    }
    invalid([] { FirState bad(Input{}); });
    invalid([] { FirState bad(Samples(257)); });
    FirState state(Input(ones).first(1));
    invalid([&] { fir_filter_q15(state, x, {}); });
}

Samples biquad_reference(const BiquadCoefficients& c, Input input) {
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    Samples output;
    for (auto sample : input) {
        const double x = sample / 32768.0;
        const double acc = (c.b0 / 32768.0) * x + (c.b1 / 32768.0) * x1 + (c.b2 / 32768.0) * x2
                         - (c.a1 / 32768.0) * y1 - (c.a2 / 32768.0) * y2;
        output.push_back(quantize(acc));
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = output.back() / 32768.0;
    }
    return output;
}

void check_biquad(const BiquadCoefficients& c, const Samples& input) {
    const auto ref = biquad_reference(c, input);
    for (auto backend : backends) {
        BiquadState state;
        Samples output(input.size());
        biquad_iir_q15(c, state, input, output, backend);
        CHECK(output == ref);
        state.reset();
        output = input;
        stream_in_place(output, [&](Output part) { biquad_iir_q15(c, state, part, part, backend); });
        CHECK(output == ref);
        const auto n = input.size();
        CHECK(state.x1 == input[n - 1] && state.x2 == input[n - 2]);
        CHECK(state.y1 == ref[n - 1] && state.y2 == ref[n - 2]);
    }
}

void biquad() {
    Samples impulse(513);
    impulse[0] = hi;
    const Samples step(1024, 23077);
    const auto input = noise(2049, 81);
    static constexpr BiquadCoefficients filters[]{
        {8192, 4096, 2048, -16384, 8192}, {16384, 0, 0, -16384, 0},
        {lo, lo, lo, lo, lo}, {hi, hi, hi, lo, hi}, {lo, lo, hi, hi, hi},
        {0, 0, -16384, 0, 0}
    };
    for (const auto& c : filters) {
        check_biquad(c, impulse);
        check_biquad(c, step);
        check_biquad(c, input);
        check_biquad(c, Samples(65, lo));
    }
    BiquadState state;
    invalid([&] { biquad_iir_q15(filters[0], state, input, {}); });
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected one suite name");
        const std::string_view suite(argv[1]);
        std::cout << "Dispatched backend: " << (resolve_backend() == Backend::AVX2 ? "AVX2" : "Scalar") << '\n';
        if (suite == "arithmetic") arithmetic();
        else if (suite == "trig") trig();
        else if (suite == "dot") dot();
        else if (suite == "fir") fir();
        else if (suite == "biquad") biquad();
        else throw std::runtime_error("unknown suite");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
