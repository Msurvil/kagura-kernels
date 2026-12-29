// SPDX-License-Identifier: MIT
#include "data.hpp"

#include <mxfp8/format.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

using test::Data;
using test::equal;
using namespace mxfp8;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

static_assert(e4m3fn(0x01) == 0x1p-9f && e4m3fn(0xfe) == -448.0f);
static_assert(std::bit_cast<std::uint32_t>(e4m3fn(0x80)) == 0x80000000u);
static_assert((std::bit_cast<std::uint32_t>(e4m3fn(0x7f)) & 0x7fc00000u) == 0x7fc00000u);
static_assert(std::bit_cast<std::uint32_t>(e8m0(255)) == 0x7fc00000u);
static_assert(e8m0(0) == 0x1p-127f && e8m0(127) == 1.0f && e8m0(254) == 0x1p127f);

constexpr auto nan_value = std::numeric_limits<float>::quiet_NaN();

float reference_value(int code) {
    const int e = (code / 8) % 16;
    const int f = code % 8;
    if (e == 15 && f == 7) {
        return nan_value;
    }
    const float magnitude = e == 0 ? f / 512.0f : std::ldexp(1.0f + f / 8.0f, e - 7);
    return code >= 128 ? -magnitude : magnitude;
}

float reference_scale(int code) {
    return code == 255 ? nan_value : std::ldexp(1.0f, code - 127);
}

void values() {
    for (int i = 0; i < 256; ++i) {
        equal(e4m3fn(static_cast<std::uint8_t>(i)), reference_value(i), i);
    }
}

void scales() {
    for (int i = 0; i < 256; ++i) {
        equal(e8m0(static_cast<std::uint8_t>(i)), reference_scale(i), i);
    }
}

void products() {
    auto d = test::all_products();
    CHECK(fused_cpu(d.view()));
    for (int i = 0; i < d.shape.n; ++i) {
        const float w = reference_value(i % 256) * reference_scale(i / 256);
        equal(d.y[i], w + 0.0f, i);
    }
}

void invalid() {
    Data d({2, 3, 32, 64});
    std::fill(d.y.begin(), d.y.end(), 42.0f);
    std::fill(d.scratch.begin(), d.scratch.end(), 7.0f);
    const auto orig = d.view();
    const auto reject = [&](Problem p) {
        CHECK(!fused_cpu(p));
        CHECK(!unfused_cpu(p, d.scratch.data(), d.scratch.size()));
    };
    CHECK(workspace_floats(orig.shape) == 12);
    for (Shape shape : {Shape{0}, Shape{9}, Shape{-1}, Shape{2, 0}, Shape{2, -1},
                        Shape{2, 3, 0, 64}, Shape{2, 3, 31, 64}, Shape{2, 3, 32, 33},
                        Shape{2, 3, 32, -32}}) {
        CHECK(workspace_floats(shape) == 0);
        auto p = orig;
        p.shape = shape;
        reject(p);
    }
    auto p = orig;
    p.wo_a.weights = nullptr;
    reject(p);
    p = orig;
    p.wo_b.scales = nullptr;
    reject(p);
    p = orig;
    p.wo_a.x = nullptr;
    reject(p);
    p = orig;
    p.residual = nullptr;
    reject(p);
    p = orig;
    p.y = nullptr;
    reject(p);
    p = orig;
    p.y = d.residual.data() + 1;
    reject(p);
    p.y = d.a.x.data();
    reject(p);
    CHECK(!unfused_cpu(orig, nullptr, 12));
    CHECK(!unfused_cpu(orig, d.scratch.data(), 11));
    CHECK(!unfused_cpu(orig, d.y.data(), 12));
    CHECK(!unfused_cpu(orig, d.b.x.data() + 1, 12));
    CHECK(!unfused_cpu(orig, d.residual.data(), 12));
    for (float v : d.y) {
        CHECK(v == 42.0f);
    }
    for (float v : d.scratch) {
        CHECK(v == 7.0f);
    }
}

void boundaries() {
    Data d({3, 5, 544, 1056});
    for (auto* group : {&d.a, &d.b}) {
        const auto k = group->x.size() / d.shape.m;
        for (std::size_t pos : {0u, 15u, 16u, 31u, 32u, 511u, 512u, 543u, 1023u, 1055u}) {
            if (pos >= k) {
                continue;
            }
            for (int row = 0; row < d.shape.n; ++row) {
                const auto index = row * k + pos;
                group->w[index] = 0x38;
                group->scales[index / 32] = static_cast<std::uint8_t>(127 + row);
            }
            for (int t = 0; t < d.shape.m; ++t) {
                group->x[t * k + pos] = static_cast<float>(-t - 1);
            }
            CHECK(fused_cpu(d.view()));
            for (int t = 0; t < d.shape.m; ++t) {
                for (int row = 0; row < d.shape.n; ++row) {
                    const int i = t * d.shape.n + row;
                    equal(d.y[i], static_cast<float>((-t - 1) * (1 << row)), i);
                }
            }
            std::fill(group->w.begin(), group->w.end(), 0);
            std::fill(group->scales.begin(), group->scales.end(), 127);
            std::fill(group->x.begin(), group->x.end(), 0.0f);
        }
    }
}

// Independent lane-major traversal with an arithmetic format decoder.
float oracle(const test::GroupData& g, int k, int row, int token) {
    std::array<float, 32> partial{};
    for (int lane = 0; lane < 32; ++lane) {
        for (int start = lane * 16; start < k; start += 512) {
            for (int col = start; col < start + 16; ++col) {
                const int i = row * k + col;
                const float w = reference_scale(g.scales[i / 32]) * reference_value(g.w[i]);
                partial[lane] = std::fma(w, g.x[token * k + col], partial[lane]);
            }
        }
    }
    for (int stride : {16, 8, 4, 2, 1}) {
        for (int i = 0; i < stride; ++i) {
            partial[i] = partial[i] + partial[i + stride];
        }
    }
    return partial.front();
}

void split_groups() {
    for (int m = 1; m <= 8; ++m) {
        Data d({m, 13, 608, 1568});
        d.randomize();
        CHECK(fused_cpu(d.view()));
        const auto fused = d.y;
        std::fill(d.y.begin(), d.y.end(), nan_value);
        CHECK(unfused_cpu(d.view(), d.scratch.data(), d.scratch.size()));
        for (int t = 0; t < m; ++t) {
            for (int row = 0; row < d.shape.n; ++row) {
                const auto i = t * d.shape.n + row;
                const float a = oracle(d.a, d.shape.k_a, row, t);
                const float b = oracle(d.b, d.shape.k_b, row, t);
                equal(d.scratch[i], a, i);
                equal(d.scratch[i + d.y.size()], b, i);
                equal(fused[i], (a + b) + d.residual[i], i);
                equal(d.y[i], fused[i], i);
            }
        }
    }
}

void rounding() {
    Data d({1, 3, 32, 32});
    // FMA preserves the low bit of the product across cancellation.
    d.a.w[0] = 0xbc;
    d.a.w[1] = 0x3c;
    d.a.x[0] = 1.0f;
    d.a.x[1] = 0x1.000002p0f;
    // Adding the residual inside either dot product would lose the 1.
    d.a.w[32] = 0x38;
    d.a.scales[1] = 152;
    d.b.x[0] = 1.0f;
    d.b.w[32] = 0xb8;
    d.b.scales[1] = 152;
    d.residual[1] = 1.0f;
    // A subnormal decoded weight must survive multiplication by a large x.
    d.a.w[66] = 0x01;
    d.a.scales[2] = 0;
    d.a.x[2] = 0x1p126f;
    CHECK(fused_cpu(d.view()));
    equal(d.y[0], 0x1.8p-23f, 0);
    equal(d.y[1], 1.0f, 1);
    equal(d.y[2], 0x1p-10f, 2);
}

void residual() {
    Data d({8, 9, 64, 128});
    d.randomize();
    const auto r = d.residual;
    std::fill(d.residual.begin(), d.residual.end(), 0.0f);
    CHECK(fused_cpu(d.view()));
    const auto dot = d.y;
    for (bool fused : {true, false}) {
        d.residual = r;
        auto p = d.view();
        p.y = d.residual.data();
        CHECK(fused ? fused_cpu(p) : unfused_cpu(p, d.scratch.data(), d.scratch.size()));
        for (std::size_t i = 0; i < r.size(); ++i) {
            equal(d.residual[i], dot[i] + r[i], i);
        }
    }
}

void nonfinite() {
    Data d({1, 6, 32, 32});
    d.a.x[0] = 1.0f;
    d.a.w[0] = 0x7f;
    d.b.w[32] = 0xff;
    d.b.scales[2] = 255;
    d.a.scales[3] = 254;
    d.a.w[96] = 0xfe;
    d.residual[4] = nan_value;
    d.residual[5] = -0.0f;
    for (bool fused : {true, false}) {
        CHECK(fused ? fused_cpu(d.view()) : unfused_cpu(d.view(), d.scratch.data(), d.scratch.size()));
        for (int i : {0, 1, 2, 4}) {
            CHECK(std::isnan(d.y[i]));
        }
        equal(d.y[3], -std::numeric_limits<float>::infinity(), 3);
        equal(d.y[5], 0.0f, 5);
    }
}

void full_shape() {
    Data d({8});
    const auto s = d.shape;
    CHECK(s.k_a + s.k_b == 4096 && s.n == 5120);
    for (int row = 0; row < s.n; ++row) {
        std::fill_n(d.a.w.data() + row * s.k_a, s.k_a, row % 2 ? 0x38 : 0xb8);
        std::fill_n(d.b.w.data() + row * s.k_b, s.k_b, 0x30);
        std::fill_n(d.b.scales.data() + row * (s.k_b / 32), s.k_b / 32, 125 + row % 4);
    }
    for (int t = 0; t < 8; ++t) {
        std::fill_n(d.a.x.data() + t * s.k_a, s.k_a, static_cast<float>(t + 1));
        std::fill_n(d.b.x.data() + t * s.k_b, s.k_b, static_cast<float>(t - 3));
    }
    for (std::size_t i = 0; i < d.y.size(); ++i) {
        d.residual[i] = static_cast<float>(i % 73) / 64.0f;
    }
    for (int m = 1; m <= 8; ++m) {
        auto p = d.view();
        p.shape.m = m;
        CHECK(fused_cpu(p));
        const auto fused = d.y;
        std::fill(d.y.begin(), d.y.end(), nan_value);
        CHECK(unfused_cpu(p, d.scratch.data(), d.scratch.size()));
        for (int i = 0; i < m * s.n; ++i) {
            const int t = i / s.n;
            const int row = i % s.n;
            const int a = (row % 2 ? 2048 : -2048) * (t + 1);
            const int b = (256 << (row % 4)) * (t - 3);
            equal(fused[i], static_cast<float>(a + b) + d.residual[i], i);
            equal(d.y[i], fused[i], i);
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"e4m3fn", values}, {"e8m0", scales}, {"products", products}, {"invalid", invalid},
        {"boundaries", boundaries}, {"split_groups", split_groups}, {"rounding", rounding},
        {"residual", residual}, {"nonfinite", nonfinite}, {"full_shape", full_shape}
    };
    for (const auto& test : tests) {
        if (argc == 2 && argv[1] == test.name) {
            test.run();
            return 0;
        }
    }
    return 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
