#include "../support/data.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using q80::Block;
using q80::Shape;
using q80::decode_scale;
using q80::quantize;
using q80::reference;
constexpr std::uint16_t one = 0x3c00;

void check(bool ok, const char* expression, int line) {
    if (!ok) {
        std::fprintf(stderr, "cpu.cpp:%d failed: %s\n", line, expression);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void layout() {
    static_assert(std::is_trivially_copyable_v<Block> && std::is_standard_layout_v<Block>);
    static_assert(sizeof(Block) == 34 && alignof(Block) == 2);
    static_assert(offsetof(Block, d) == 0 && offsetof(Block, qs) == 2);
    static_assert(decode_scale(one) == 1.0f && decode_scale(0x8001) == -0x1p-24f);
    static_assert(Shape{5, 5120, 5120}.valid());
    const Block block{one, {-128, -1, 0, 127}};
    const auto bytes = std::bit_cast<std::array<std::uint8_t, 34>>(block);
    CHECK(bytes[2] == 128 && bytes[3] == 255 && bytes[4] == 0 && bytes[5] == 127);
}

void scales() {
    for (unsigned i = 0; i < 65536; ++i) {
        const float actual = decode_scale(static_cast<std::uint16_t>(i));
        const int exponent = (i >> 10) & 31;
        const int fraction = i & 1023;
        CHECK(std::signbit(actual) == ((i & 32768) != 0));
        if (exponent == 31) {
            CHECK(fraction ? std::isnan(actual) : std::isinf(actual));
        } else {
            const float magnitude = exponent == 0
                ? std::ldexp(static_cast<float>(fraction), -24)
                : std::ldexp(static_cast<float>(1024 + fraction), exponent - 25);
            CHECK(same(actual, (i & 32768) ? -magnitude : magnitude));
        }
    }
}

void quantization() {
    std::array<float, 32> input{};
    std::array<Block, 1> output{};
    for (std::uint16_t bits = 0; bits < 0x7c00; ++bits) {
        input[0] = -127.0f * decode_scale(bits);
        CHECK(quantize(input, output));
        CHECK(output[0].d == bits);
        CHECK(output[0].qs[0] == (bits == 0 ? 0 : -127));
    }
    input = {127.0f, 1.5f, -1.5f, 0.4999f, -0.5f, -127.0f};
    CHECK(quantize(input, output));
    CHECK(output[0].d == one);
    CHECK(output[0].qs[1] == 2 && output[0].qs[2] == -2 && output[0].qs[3] == 0);
    CHECK(output[0].qs[4] == -1 && output[0].qs[5] == -127);
    input = {127.0f * (1.0f + 0x1p-11f)};
    CHECK(quantize(input, output) && output[0].d == one);
    input = {127.0f * (1.0f + 3.0f * 0x1p-11f)};
    CHECK(quantize(input, output) && output[0].d == one + 2);
    input = {127.0f * 0x1p-25f};
    CHECK(quantize(input, output) && output[0].d == 0 && output[0].qs[0] == 0);
    input = {127.0f * 0x1.002p-14f};
    CHECK(quantize(input, output) && output[0].d == 0x0400);
}

void invalid() {
    std::array<Block, 4> data{};
    std::array<float, 4> y{9, 9, 9, 9};
    constexpr Shape good{2, 2, 64};
    constexpr Shape bad[] = {{0,1,32}, {9,1,32}, {-1,1,32}, {1,-1,32}, {1,0,32},
                             {1,1,-32}, {1,1,0}, {1,1,31}, {1,1,33}, {1,1,63}};
    for (auto s : bad) CHECK(!reference(s, data, data, y));
    CHECK(!reference(good, std::span(data).first(3), data, y));
    CHECK(!reference(good, data, std::span(data).first(3), y));
    CHECK(!reference(good, data, data, std::span(y).first(3)));
    CHECK(!reference({8, 2147483647, 2147483616}, data, data, y));
    for (float v : y) CHECK(v == 9);
    std::array<float, 32> values{};
    CHECK(!quantize({}, data));
    CHECK(!quantize(std::span(values).first(31), data));
    CHECK(!quantize(values, {}));
    for (auto v : {std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::quiet_NaN(), -1.0e10f}) {
        values[15] = v;
        CHECK(!quantize(values, data));
    }
}

void decode() {
    std::array<Block, 2> w{{{0x3800, {1, -2, 3}}, {0xc000, {3, 4, -1}}}};
    std::array<Block, 1> x{{{0x4000, {-4, 5, 6}}}};
    std::array<float, 4> y{-7, -7, -7, -7};
    CHECK(reference({1, 2, 32}, w, x, std::span(y).subspan(1, 2)));
    CHECK(y[1] == 4 && y[2] == -8 && y[0] == -7 && y[3] == -7);
}

void extremes() {
    std::array<Block, 1> w{}, x{};
    std::array<float, 1> y{};
    for (auto& q : w[0].qs) q = -128;
    for (int code : {-128, 127, 0}) {
        for (auto& q : x[0].qs) q = static_cast<std::int8_t>(code);
        for (int bits : {0, 0x8000, 1, 0x8001, 0x400, 0x3c00, 0x7bff}) {
            w[0].d = x[0].d = static_cast<std::uint16_t>(bits);
            const float d = decode_scale(w[0].d);
            CHECK(reference({1, 1, 32}, w, x, y));
            CHECK(same(y[0], 0.0f + (d * d) * static_cast<float>(-128 * code * 32)));
        }
    }
}

void verify() {
    // One-hot tokens probe both ends of each block and the output stride.
    std::array<Block, 6> w{};
    std::array<Block, 10> x{};
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 64; ++k) {
            auto& block = w[2 * r + k / 32];
            block.d = one;
            block.qs[k % 32] = static_cast<std::int8_t>(k - 20 * r);
        }
    }
    constexpr int positions[] = {0, 1, 31, 32, 63};
    for (int t = 0; t < 5; ++t) {
        Block& b = x[2 * t + positions[t] / 32];
        b.d = one;
        b.qs[positions[t] % 32] = 1;
    }
    std::array<float, 15> y{};
    CHECK(reference({5, 3, 64}, w, x, y));
    for (int t = 0; t < 5; ++t) {
        for (int r = 0; r < 3; ++r) CHECK(y[t * 3 + r] == positions[t] - 20 * r);
    }
}

void reduction() {
    // Group 0 + group 4 cancels exactly before group 1 is added. A serial
    // block sum would lose the unit contribution between +2^24 and -2^24.
    std::array<Block, 33> w{}, x{};
    w[0] = x[0] = {0x6c00, {1}};
    w[4] = x[4] = {one, {1}};
    w[16] = {0xec00, {1}};
    x[16] = x[0];
    std::array<float, 1> y{};
    CHECK(reference({1, 1, 33 * 32}, w, x, y) && y[0] == 1);
    w[32] = x[32] = {one, {1}};
    CHECK(reference({1, 1, 33 * 32}, w, x, y) && y[0] == 1);
}

// Dequantize each element independently in double. For a single block
// the exact sum needs at most 41 significant bits. Round once per block.
float independent(const Block* w, const Block* x, int count) {
    float s[8]{};
    for (int g = 0; g < 8; ++g) {
        for (int base = g * 4; base < count; base += 32) {
            for (int i = base; i < (std::min)(base + 4, count); ++i) {
                double sum = 0;
                for (int q = 0; q < 32; ++q) {
                    const double a = static_cast<double>(decode_scale(w[i].d)) * w[i].qs[q];
                    const double b = static_cast<double>(decode_scale(x[i].d)) * x[i].qs[q];
                    sum += a * b;
                }
                s[g] += static_cast<float>(sum);
            }
        }
    }
    return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
}

void randomized() {
    constexpr int n = 7;
    for (int count : {1, 2, 3, 4, 5, 31, 32, 33, 36, 160, 163}) {
        std::vector<Block> w(n * count), x(8 * count);
        sample::fill(w, 982 + count);
        sample::fill(x, 71);
        std::array<float, n * 8 + 1> y{};
        for (int m = 1; m <= 8; ++m) {
            y.fill(19.0f);
            CHECK(reference({m, n, count * 32}, w, x, y));
            CHECK(y[m * n] == 19.0f);
            for (int t = 0; t < m; ++t) {
                for (int r = 0; r < n; ++r) {
                    const float expected = independent(w.data() + r * count, x.data() + t * count, count);
                    CHECK(same(y[t * n + r], expected));
                }
            }
        }
    }
}

void full_shape() {
    constexpr int n = sample::dimension, blocks = n / 32;
    std::vector<Block> w(n * blocks), x(5 * blocks);
    std::vector<float> y(5 * n);
    for (int i = 0; i < n * blocks; ++i) {
        w[i].d = one;
        w[i].qs[i % 32] = static_cast<std::int8_t>(i / blocks % 127);
    }
    for (int i = 0; i < 5 * blocks; ++i) {
        x[i].d = one;
        for (auto& q : x[i].qs) q = static_cast<std::int8_t>(i / blocks - 2);
    }
    CHECK(reference({5, n, n}, w, x, y));
    for (int i = 0; i < 5 * n; ++i) {
        CHECK(y[i] == blocks * ((i % n) % 127) * (i / n - 2));
    }
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    const Test tests[] = {{"layout", layout}, {"scales", scales}, {"quantization", quantization},
                          {"invalid", invalid}, {"decode", decode}, {"extremes", extremes},
                          {"verify", verify}, {"reduction", reduction}, {"randomized", randomized},
                          {"full_shape", full_shape}};
    for (const auto& test : tests) {
        if (argc == 2 && argv[1] == test.name) {
            test.run();
            return 0;
        }
    }
    return 2;
}
