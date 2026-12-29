#include "sm86_lora/runtime.hpp"
#include "../support/data.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace {

using namespace sm86_lora;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

static_assert(decode_e4m3(0x38) == 1.0f && decode_e4m3(0xfe) == -448.0f);
static_assert(decode_e8m0(127) == 1.0f && decode_e8m0(0) == 0x1p-127f);
static_assert(workspace_elements(8) == 512 && workspace_elements(9) == 0);

double scalar_value(unsigned code) {
    const int exponent = (code >> 3) & 15;
    const int fraction = code & 7;
    if (exponent == 15 && fraction == 7) return std::numeric_limits<double>::quiet_NaN();
    const double v = exponent ? std::ldexp(1.0 + fraction / 8.0, exponent - 7)
                              : std::ldexp(static_cast<double>(fraction), -9);
    return code < 128 ? v : -v;
}

void e4m3() {
    for (int i = 0; i < 256; ++i) {
        const float got = decode_e4m3(static_cast<std::uint8_t>(i));
        const double expected = scalar_value(i);
        if (std::isnan(expected)) CHECK(std::isnan(got));
        else {
            CHECK(got == expected);
            CHECK(std::signbit(got) == std::signbit(expected));
        }
    }
}

void e8m0() {
    for (int i = 0; i < 255; ++i)
        CHECK(decode_e8m0(static_cast<std::uint8_t>(i)) == std::ldexp(1.0, i - 127));
    CHECK(std::isnan(decode_e8m0(255)));
}

void invalid() {
    const float x = 1;
    float output = 41.0f;
    std::uint8_t byte = 0;
    Layer layer{1, &x, &byte, &byte, &output};
    for (int m : {-1, 0, 9, 1024}) {
        auto bad = layer;
        bad.m = m;
        CHECK(!reference(bad));
        CHECK(workspace_elements(m) == 0);
    }
    for (int r : {-8, 1, 7, 9, 24, 48, 65, 128})
        CHECK(!reference(layer, {&x, &x, r, 1}));
    CHECK(!reference({1, nullptr, &byte, &byte, &output}));
    CHECK(!reference({1, &x, nullptr, &byte, &output}));
    CHECK(!reference({1, &x, &byte, nullptr, &output}));
    CHECK(!reference({1, &x, &byte, &byte, nullptr}));
    CHECK(!reference(layer, {nullptr, &x, 8, 1}));
    CHECK(!reference(layer, {&x, nullptr, 16, 0}));
    CHECK(!reference(layer, {&x, &x, 32, std::numeric_limits<float>::infinity()}));
    CHECK(!reference(layer, {&x, &x, 64, std::numeric_limits<float>::quiet_NaN()}));
    CHECK(output == 41.0f);
}

void layout() {
    // Independently known values at both sides of a group boundary and the
    // last byte of each row. Distinct scales also detect transposed indexing.
    std::vector<std::uint8_t> w(weight_bytes), s(scale_bytes, 127);
    std::vector<float> x(max_batch * K), y(max_batch * N + 2, -1234.0f);
    for (int n = 0; n < N; ++n) {
        w[n * K] = 0x38;
        w[n * K + 31] = 0xc0;
        w[n * K + 32] = 0x3c;
        w[n * K + K - 1] = 0x01;
        s[n * blocks_per_row] = static_cast<std::uint8_t>(127 + n % 3);
        s[n * blocks_per_row + 1] = 126;
        s[(n + 1) * blocks_per_row - 1] = 136;
    }
    for (int m = 0; m < max_batch; ++m) {
        x[m * K] = static_cast<float>(m);
        x[m * K + 31] = 1;
        x[m * K + 32] = 4;
        x[m * K + K - 1] = -5;
    }
    CHECK(reference({max_batch, x.data(), w.data(), s.data(), y.data() + 1}));
    CHECK(y.front() == -1234.0f && y.back() == -1234.0f);
    for (int m = 0; m < max_batch; ++m)
        for (int n = 0; n < N; ++n)
            CHECK(y[1 + m * N + n] == (m - 2) * (1 << (n % 3)) - 2);
}

// Accumulate selected dense outputs in double, with arithmetic decoding and
// independent indexing, so parity does not rely on a second call to reference().
double independent(const Layer& layer, const Adapter& adapter, int m, int n) {
    const float* input = layer.x + m * K;
    double base = 0;
    for (int k = 0; k < K; ++k) {
        const int i = n * K + k;
        base += std::ldexp(input[k] * scalar_value(layer.weights[i]), layer.scales[i / 32] - 127);
    }
    double lora = 0;
    for (int r = 0; r < adapter.rank; ++r) {
        double dot = 0;
        for (int k = 0; k < K; ++k)
            dot += static_cast<double>(input[k]) * adapter.a[r * K + k];
        lora += dot * adapter.b[n * adapter.rank + r];
    }
    return base + lora * adapter.scale;
}

void rank_parity(int rank) {
    sample::Problem data;
    for (int batch = 1; batch <= max_batch; ++batch) {
        const auto layer = data.layer(batch);
        const auto adapter = data.adapter(rank, batch % 2 ? -0.75f : 0.5f);
        std::fill(data.y.begin(), data.y.end(), -9999.0f);
        CHECK(reference(layer, adapter));
        for (int m = 0; m < batch; ++m) {
            for (int n : {0, 1, 31, 32, 713, 3001, N - 1}) {
                const double expected = independent(layer, adapter, m, n);
                const float got = layer.y[m * N + n];
                CHECK(std::abs(got - expected) <= 5e-5 + 2e-5 * std::abs(expected));
            }
        }
        CHECK(std::all_of(data.y.begin(), data.y.begin() + batch * N,
                          [](float y) { return std::isfinite(y) && y != -9999.0f; }));
        CHECK(std::all_of(data.y.begin() + batch * N, data.y.end(),
                          [](float y) { return y == -9999.0f; }));
    }
}

void toggle() {
    sample::Problem data(1);
    const auto layer = data.layer(1);
    const auto w = data.weights;
    const auto s = data.scales;
    CHECK(reference(layer));
    const auto base = data.y;
    CHECK(reference(layer, data.adapter(64)));
    CHECK(base != data.y);
    CHECK(reference(layer, {}));
    CHECK(base == data.y);
    CHECK(reference(layer, data.adapter(8)));
    CHECK(base != data.y);
    std::fill(data.a.begin(), data.a.end(), std::numeric_limits<float>::quiet_NaN());
    CHECK(reference(layer, data.adapter(32, -0.0f)));
    CHECK(base == data.y);
    CHECK(data.weights == w && data.scales == s);
}

void special() {
    std::vector<std::uint8_t> w(weight_bytes), s(scale_bytes, 127);
    std::vector<float> x(K, 1), y(N);
    w[0] = 0x7f;
    w[K] = 0xff;
    s[2 * blocks_per_row] = 255;
    w[3 * K] = 0x38;
    s[3 * blocks_per_row] = 0;
    w[4 * K] = 0x40;
    s[4 * blocks_per_row] = 254;
    CHECK(reference({1, x.data(), w.data(), s.data(), y.data()}));
    CHECK(std::isnan(y[0]) && std::isnan(y[1]) && std::isnan(y[2]));
    CHECK(y[3] == 0x1p-127f && std::isinf(y[4]) && y[4] > 0);
    CHECK(y[5] == 0);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name(argv[1]);
    if (name == "e4m3") e4m3();
    else if (name == "e8m0") e8m0();
    else if (name == "invalid") invalid();
    else if (name == "layout") layout();
    else if (name == "rank8") rank_parity(8);
    else if (name == "rank16") rank_parity(16);
    else if (name == "rank32") rank_parity(32);
    else if (name == "rank64") rank_parity(64);
    else if (name == "toggle") toggle();
    else if (name == "special") special();
    else return EXIT_FAILURE;
}
