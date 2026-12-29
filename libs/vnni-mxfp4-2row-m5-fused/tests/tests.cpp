// SPDX-License-Identifier: MIT
#include "reference.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {
using namespace mxfp4;
using namespace reference;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s(%d) failed %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); } } while (false)

constexpr Backend backends[]{Backend::scalar, Backend::avx2, Backend::vnni};
constexpr Rows tilings[]{Rows::one, Rows::two};

template<class F>
void each_kernel(F test) {
    for (auto backend : backends)
        if (available(backend))
            for (auto rows : tilings) test(Options{backend, rows});
}

void format() {
    static_assert(sizeof(Block) == 17 && offsetof(Block, data) == 1);
    static_assert(e8m0(0) == 0x1p-127f && e8m0(254) == 0x1p127f);
    static_assert(e2m1(7) == 6 && e2m1(15) == -6);
    for (int e = 0; e < 255; ++e)
        CHECK(e8m0(static_cast<std::uint8_t>(e)) == std::ldexp(1.0f, e - 127));
    CHECK(std::isnan(e8m0(255)));
    CHECK(std::signbit(e2m1(8)) && !std::signbit(e2m1(0)));
    Block b{127, {}};
    for (std::uint8_t c = 0; c < 16; ++c) {
        b.data[0] = c;
        CHECK(e2m1(c) == weight(b, 0));
    }
    CHECK(blocks(0) == 0 && blocks(31) == 1 && blocks(32) == 1 && blocks(33) == 2);
}

void quantization() {
    std::array<float, 66> x{};
    x[0] = 127; x[1] = -127; x[2] = -0.5f; x[31] = 0.5f;
    x[32] = -1; x[65] = 254;
    std::array<Q8, 4> q;
    for (auto& b : q) std::fill_n(b.lanes, 32, 42);
    CHECK(quantize(33, 2, x, q) == Status::ok);
    CHECK(q[0].scale == 1 && q[0].lanes[0] == 127 && q[0].lanes[16] == -127);
    CHECK(q[0].lanes[1] == -1 && q[0].lanes[31] == 1);
    CHECK(q[1].scale == 0 && q[2].lanes[0] == -127 && q[3].scale == 2);
    for (int k = 1; k < 32; ++k) CHECK(!q[1].lanes[k] && !q[2].lanes[k] && !q[3].lanes[k]);
    x.fill(0);
    x[0] = std::numeric_limits<float>::denorm_min();
    x[32] = std::numeric_limits<float>::max();
    CHECK(quantize(33, 1, x, q) == Status::ok);
    CHECK(q[0].scale == x[0] && q[0].lanes[0] == 1);
    CHECK(q[1].lanes[0] == 127 && std::isfinite(q[1].scale));
    x[0] = std::numeric_limits<float>::quiet_NaN();
    x[32] = std::numeric_limits<float>::infinity();
    CHECK(quantize(33, 1, x, q) == Status::ok);
    CHECK(std::isnan(q[0].scale) && std::isnan(q[1].scale));
}

void nibble_order() {
    Block w[3]{};
    for (int r = 0; r < 3; ++r) {
        w[r].exponent = static_cast<std::uint8_t>(126 + r);
        for (int k = 0; k < 16; ++k)
            w[r].data[k] = static_cast<std::uint8_t>((k + 1) * 17 + r * 7);
    }
    for (std::size_t pos = 0; pos < 32; ++pos) {
        float x[32 * 5]{};
        for (int m = 0; m < 5; ++m) x[32 * m + pos] = (m - 2) * 127.0f;
        Q8 q[5];
        CHECK(quantize(32, 5, x, q) == Status::ok);
        each_kernel([&](Options o) {
            float y[15]{};
            CHECK(project(3, 32, 5, w, q, y, o) == Status::ok);
            for (int m = 0; m < 5; ++m)
                for (int r = 0; r < 3; ++r)
                    CHECK(y[3 * m + r] == weight(w[r], pos) * x[32 * m + pos]);
        });
    }
}

void check_projection(std::size_t rows, std::size_t width, std::size_t m) {
    Random rng;
    auto w = rng.weights(rows, width);
    auto x = rng.inputs(m * width);
    std::vector<Q8> q(m * blocks(width));
    CHECK(quantize(width, m, x, q) == Status::ok);
    Doubles rounded(x.size());
    for (std::size_t t = 0; t < m; ++t) {
        for (std::size_t k = 0; k < width; ++k) {
            const auto& b = q[k / 32 * m + t];
            rounded[t * width + k] = static_cast<double>(b.scale) * b.lanes[k % 32 / 2 + k % 2 * 16];
        }
    }
    const auto ref = matmul(w, rows, width, m, rounded);
    each_kernel([&](Options o) {
        Floats y(rows * m + 2, 1234);
        CHECK(project(rows, width, m, w, q, std::span(y).subspan(1, rows * m), o) == Status::ok);
        CHECK(y.front() == 1234 && y.back() == 1234);
        for (std::size_t k = 0; k < rows * m; ++k)
            CHECK(std::abs(y[k + 1] - ref[k]) < 2e-5 * (1 + std::abs(ref[k])));
    });
}

void projection() {
    for (std::size_t m = 1; m <= 8; ++m) check_projection(10, 5120, m);
}

void tails() {
    for (auto width : {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127})
        for (auto rows : {1, 2, 5})
            for (auto m : {1, 5, 8}) check_projection(rows, width, m);
}

void extremal() {
    Block w[2]{};
    std::fill_n(w[0].data, 16, 0x77);
    std::fill_n(w[1].data, 16, 0xff);
    Q8 q[5]{};
    for (auto& b : q) {
        b.scale = 1;
        std::fill_n(b.lanes, 32, -127);
    }
    each_kernel([&](Options o) {
        float y[10];
        w[0].exponent = w[1].exponent = 127;
        CHECK(project(2, 32, 5, w, q, y, o) == Status::ok);
        CHECK(y[0] == -127 * 6 * 32 && y[1] == 127 * 6 * 32);
        w[0].exponent = 0;
        w[1].exponent = 255;
        CHECK(project(2, 32, 5, w, q, y, o) == Status::ok);
        CHECK(y[0] == std::ldexp(-127 * 6 * 32.0f, -127) && std::isnan(y[1]));
        w[0].exponent = 254;
        w[1].exponent = 1;
        for (auto& b : q) b.scale = 0x1p-16f;
        CHECK(project(2, 32, 5, w, q, y, o) == Status::ok);
        CHECK(y[0] == std::ldexp(-127 * 6 * 32.0f, 111));
        for (auto& b : q) b.scale = 1;
    });
}

void validation() {
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    Q8 q[2]{};
    float x[4]{}, y[4]{-7};
    Block w[2]{};
    const Expert e{w, w, w};
    for (std::size_t bad : {std::size_t{0}, std::size_t{9}, huge}) {
        CHECK(quantize(1, bad, x, q) == Status::invalid_argument);
        CHECK(project(1, 1, bad, w, q, y) == Status::invalid_argument);
        CHECK(fused({1, 1, bad}, e, x, q, y) == Status::invalid_argument);
    }
    CHECK(fused({0, 1, 1}, e, x, q, y) == Status::invalid_argument);
    CHECK(fused({1, 0, 1}, e, x, q, y) == Status::invalid_argument);
    CHECK(project(0, 1, 1, w, q, y) == Status::invalid_argument);
    CHECK(quantize(0, 1, x, q) == Status::invalid_argument);
    CHECK(quantize(huge, 8, x, q) == Status::short_buffer);
    CHECK(quantize(2, 1, x, {}) == Status::short_buffer);
    CHECK(project(huge, huge, 1, w, q, y) == Status::short_buffer);
    CHECK(project(2, 1, 2, w, q, {}) == Status::short_buffer);
    CHECK(project(2, 1, 2, w, {}, y) == Status::short_buffer);
    CHECK(fused({huge, huge, 8}, e, x, q, y) == Status::short_buffer);
    CHECK(fused({2, 2, 2}, e, x, q, y) == Status::short_buffer);
    CHECK(fused_q8({2, 2, 1}, e, {}, q, y) == Status::short_buffer);
    CHECK(fused_q8({2, 2, 1}, e, q, {}, y) == Status::short_buffer);
    CHECK(fused({2, 2, 1}, {{}, w, w}, x, q, y) == Status::short_buffer);
    CHECK(fused({2, 2, 1}, {w, {}, w}, x, q, y) == Status::short_buffer);
    CHECK(fused({2, 2, 1}, {w, w, {}}, x, q, y) == Status::short_buffer);
    CHECK(fused({2, 2, 1}, e, {}, q, y) == Status::short_buffer);
    CHECK(fused({2, 2, 1}, e, x, q, {}) == Status::short_buffer);
    CHECK(y[0] == -7);
}

void dispatch() {
    const auto best = best_backend();
    std::printf("Dispatch %s\n", best == Backend::vnni ? "vnni" :
                best == Backend::avx2 ? "avx2" : "scalar");
    CHECK(available(Backend::automatic) && available(Backend::scalar) && available(best));
    CHECK(best != Backend::automatic);
    CHECK(available(Backend::vnni) == (best == Backend::vnni));
    Block w[]{Block{127, {0x02}}};
    Q8 q[]{Q8{1, {1}}};
    float y[]{0};
    for (auto backend : {Backend::automatic, Backend::scalar, Backend::avx2, Backend::vnni,
                         static_cast<Backend>(99)}) {
        y[0] = -1;
        const auto status = project(1, 1, 1, w, q, y, {backend});
        CHECK(status == (available(backend) ? Status::ok : Status::unsupported_backend));
        CHECK(y[0] == (available(backend) ? 1 : -1));
    }
    CHECK(project(1, 1, 1, w, q, y, {best, static_cast<Rows>(3)}) == Status::invalid_argument);
}

void fused_cases() {
    const Shape s{1, 1, 5};
    Block g[]{Block{127, {2}}}, u[]{Block{127, {4}}}, d[]{Block{127, {10}}};
    float x[]{-100, -1, 0, 1, 100};
    each_kernel([&](Options o) {
        Q8 scratch[10];
        float out[5];
        CHECK(fused(s, {g, u, d}, x, scratch, out, o) == Status::ok);
        for (int t = 0; t < 5; ++t) {
            const double ref = -2.0 * x[t] * x[t] / (1 + std::exp(-static_cast<double>(x[t])));
            CHECK(std::abs(out[t] - ref) <= 2e-6 * std::abs(ref) + 1e-41);
        }
        CHECK(out[2] == 0);
    });
}

void accuracy(std::size_t h, std::size_t i) {
    Random rng;
    auto g = rng.weights(i, h);
    auto u = rng.weights(i, h);
    auto d = rng.weights(h, i);
    auto x = rng.inputs(max_tokens * h);
    const Expert e{g, u, d};
    const auto ref = expert({h, i, max_tokens}, e, x);
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        const Shape s{h, i, m};
        std::vector<Q8> q(blocks(h) * m);
        std::vector<Q8> scratch(q.size() + blocks(i) * m);
        const auto inputs = std::span(x).first(m * h);
        const auto expected = std::span(ref).first(m * h);
        CHECK(quantize(h, m, inputs, q) == Status::ok);
        Floats a(m * h), b(m * h);
        double minimum = 1;
        each_kernel([&](Options o) {
            CHECK(fused(s, e, inputs, scratch, a, o) == Status::ok);
            auto temp = std::span(scratch).first(scratch.size() - q.size());
            CHECK(fused_q8(s, e, q, temp, b, o) == Status::ok);
            CHECK(a == b);
            minimum = std::min(minimum, min_cosine(a, expected, h));
        });
        std::printf("H=%zu I=%zu M=%zu min cosine %.9f\n", h, i, m, minimum);
        CHECK(minimum >= 0.9995);
    }
}

void all_tokens() { accuracy(257, 99); }
void full_shape() { accuracy(5120, 2304); }

void backend_parity() {
    Random rng;
    constexpr std::size_t h = 319, i = 131;
    const auto g = rng.weights(i, h), u = rng.weights(i, h), d = rng.weights(h, i);
    const auto x = rng.inputs(h * max_tokens);
    const Expert e{g, u, d};
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        const Shape s{h, i, m};
        std::vector<Q8> scratch((blocks(h) + blocks(i)) * m);
        Floats scalar(m * h), simd(m * h), automatic(m * h);
        CHECK(fused(s, e, x, scratch, scalar, {Backend::scalar}) == Status::ok);
        const Doubles ref(scalar.begin(), scalar.end());
        for (auto rows : tilings) {
            CHECK(fused(s, e, x, scratch, automatic, {Backend::automatic, rows}) == Status::ok);
            CHECK(min_cosine(automatic, ref, h) > 0.99999);
            for (auto backend : {Backend::avx2, Backend::vnni}) {
                if (!available(backend)) continue;
                CHECK(fused(s, e, x, scratch, simd, {backend, rows}) == Status::ok);
                CHECK(simd == automatic);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    constexpr Test cases[]{
        {"format", format}, {"quantization", quantization}, {"nibble_order", nibble_order},
        {"projection", projection}, {"tails", tails}, {"extremal", extremal},
        {"validation", validation}, {"dispatch", dispatch}, {"fused", fused_cases},
        {"backend_parity", backend_parity}, {"all_tokens", all_tokens}, {"full_shape", full_shape}
    };
    bool found = false;
    for (const auto& test : cases) {
        if (argc == 1 || test.name == argv[1]) {
            test.run();
            found = true;
        }
    }
    return found ? 0 : 2;
}
