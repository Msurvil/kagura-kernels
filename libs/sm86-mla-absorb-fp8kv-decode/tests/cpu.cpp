// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <limits>
#include <numeric>
#include <string_view>

std::size_t allocation_count() noexcept;

namespace {
using namespace fixture;

float e4m3_value(int mag) {
    const int exponent = mag / 8;
    const int fraction = mag % 8;
    if (exponent == 0) return std::ldexp(static_cast<float>(fraction), -9);
    return std::ldexp(1.0f + static_cast<float>(fraction) / 8.0f, exponent - 7);
}

void fp8_codes() {
    for (int code = 0; code < 256; ++code) {
        const auto x = decode(static_cast<std::uint8_t>(code));
        const int mag = code & 127;
        check(std::signbit(x) == (code >= 128), "wrong sign");
        if (mag == 127) check(std::isnan(x), "missing NaN");
        else check(std::abs(x) == e4m3_value(mag), "incorrect FP8 magnitude");
        check(encode(x) == code, "code failed round trip");
    }
}

void fp8_rounding() {
    for (int mag = 0; mag < 126; ++mag) {
        const float a = e4m3_value(mag);
        const float b = e4m3_value(mag + 1);
        const float mid = (a + b) * 0.5f;
        for (int sign : {0, 128}) {
            auto bits = [sign](float x) { return encode(sign ? -x : x); };
            check(bits(std::nextafter(mid, a)) == sign + mag, "below midpoint");
            check(bits(mid) == sign + mag + (mag & 1), "ties to even");
            check(bits(std::nextafter(mid, b)) == sign + mag + 1, "above midpoint");
        }
    }
    check(encode(464.0f) == 126 && encode(-1e20f) == 254, "saturation");
    check(encode(std::numeric_limits<float>::infinity()) == 126, "infinite saturation");
    check(encode(std::numeric_limits<float>::quiet_NaN()) == 127, "NaN input");
}

void cache_scales() {
    for (int block : {32, 64, 128, 256, 512}) {
        Sample a({1, 1, 1, block, 1}, {3, 0});
        std::fill_n(a.c.data(), d_c, 0.0f);
        a.c[0] = -0.0f;
        a.c[d_c] = -224;
        a.pe[0] = -112;
        a.pe[d_rope] = 448;
        a.repack();
        check(a.cs[0] == 1 && a.packed_c[0] == 128, "signed zero block");
        check(a.cs[d_c / block] == 0.5f && a.packed_c[d_c] == 254, "latent scale");
        check(a.ps[0] == 0.25f && a.ps[d_rope / std::min(d_rope, block)] == 1, "rope scale");
        std::vector<float> c(a.c.size()), pe(a.pe.size());
        unpack_kv(3, block, a.packed(), c.data(), pe.data());
        auto verify = [](const auto& original, const auto& restored, const auto& scales, int step) {
            for (std::size_t i = 0; i < original.size(); ++i) {
                const float scale = scales[i / step];
                check(std::abs(original[i] - restored[i]) <= 16.001f * scale, "quantization bound");
                if (i % step == 0) {
                    float peak = 0;
                    for (int j = 0; j < step; ++j) peak = std::max(peak, std::abs(original[i + j]));
                    check(scale == (peak ? peak / 448 : 1), "incorrect per-block scale");
                }
            }
        };
        verify(a.c, c, a.cs, block);
        verify(a.pe, pe, a.ps, std::min(block, d_rope));
        a.c[0] = std::numeric_limits<float>::max();
        a.c[d_c * 2] = std::numeric_limits<float>::denorm_min();
        std::fill(a.c.begin() + d_c * 2 + 1, a.c.end(), 0.0f);
        a.repack();
        unpack_kv(3, block, a.packed(), c.data(), pe.data());
        check(std::isfinite(c[0]) && c[0] > 3.0e38f && c[d_c * 2] == a.c[d_c * 2],
              "scale range");
    }
}

void explicit_absorbed() {
    constexpr int dk = 17, dv = 11;
    Sample a({2, 3, 8, 128, 0.18f}, {53, 27});
    std::vector<float> wk(a.p.heads * dk * d_c), wv(a.p.heads * dv * d_c);
    std::vector<float> nope(a.queries * dk), expected(a.queries * dv), actual(expected.size());
    Generator g{42};
    g.fill(nope);
    g.fill(wk, 0.1f);
    g.fill(wv, 0.1f);
    Projections w{dk, dv, wk.data(), wv.data()};
    absorb_queries(a.p, w, nope.data(), a.q.data());
    a.indices[2] = -1;
    for (int top_k : {27, 0}) {
        a.m.top_k = top_k;
        explicit_fp32(a.p, a.m, w, nope.data(), a.rope.data(), a.kv(), a.mask(), expected.data());
        const auto latent = a.oracle();
        project_values(a.p, w, latent.data(), actual.data());
        compare("explicit vs projected absorbed", actual, expected, 3e-5f);
    }
}

void sparse_identity() {
    Sample a({2, 2, 8, 512, attention_scale}, {2048, 2048});
    for (int r = 0; r < a.p.rows; ++r)
        std::iota(a.indices.begin() + r * 2048, a.indices.begin() + (r + 1) * 2048, 0);
    a.run();
    const auto sparse = a.out;
    const auto expected = a.oracle();
    a.m.top_k = 0;
    a.run();
    check(sparse == a.out && expected == a.oracle(), "identity mask must match exactly");
}

void sparse_padding() {
    Sample a({3, 2, 8, 32, 1}, {3, 5});
    a.indices = {2, -1, 0, -1, 2,  -1, -1, -1, -1, -1,  1, -1, 3, -2, 4};
    std::fill(a.q.begin(), a.q.end(), 0);
    std::fill(a.rope.begin(), a.rope.end(), 0);
    for (int i = 0; i < 3; ++i) std::fill_n(a.c.data() + i * d_c, d_c, float(3 * i));
    a.repack();
    a.run();
    const auto expected = a.oracle();
    constexpr float answers[] = {4, 0, 3};
    for (std::size_t i = 0; i < a.out.size(); ++i) {
        const float answer = answers[i / (2 * d_c)];
        check(a.out[i] == answer && expected[i] == answer, "mask, multiplicity or empty row");
    }
    for (int s = 0; s < 8; ++s) {
        const int part = (1 * a.p.heads) * 8 + s;
        check(a.work().sum_exp[part] == 0 && a.work().max_l[part] ==
              -std::numeric_limits<float>::infinity(), "empty split identity");
    }
}

void split_k() {
    Sample a({2, 4, 8, 64, attention_scale}, {509, 241});
    for (int top_k : {241, 0}) {
        a.m.top_k = top_k;
        const auto reference = a.oracle();
        a.p.splits = 1;
        split_fp32(a.p, a.m, a.query(), a.kv(), a.mask(), a.work(), a.out.data());
        const auto one = a.out;
        a.run();
        const auto packed_one = a.out;
        a.p.splits = 8;
        split_fp32(a.p, a.m, a.query(), a.kv(), a.mask(), a.work(), a.out.data());
        compare("FP32 splits 1 vs 8", one, a.out, 5e-6f);
        compare("FP32 splits 8 vs oracle", a.out, reference, 5e-6f);
        a.run();
        compare("FP8 splits 1 vs 8", packed_one, a.out, 5e-6f);
        compare("FP8 vs unpacked oracle", a.out, a.oracle(true), 5e-6f);
    }
}

void extreme_logits() {
    Sample a({2, 1, 8, 128, 1}, {16, 0});
    std::fill(a.q.begin(), a.q.end(), 0);
    std::fill(a.rope.begin(), a.rope.end(), 0);
    a.rope[0] = 10000;
    a.rope[d_rope] = -10000;
    for (int t = 0; t < a.m.seq_len; ++t) {
        std::fill_n(a.c.data() + t * d_c, d_c, static_cast<float>(t));
        a.pe[t * d_rope] = (t == 3 || t == 12) ? 4.0f : (t == 0 ? -4.0f : 1.0f);
    }
    a.repack();
    a.run();
    compare("large logits", a.out, a.oracle(), 1e-5f);
    check(std::abs(a.out[0] - 7.5f) < 1e-5f && a.out[d_c] == 0, "max tie or negative scores");
}

void fp8_accuracy() {
    Sample a({1, 16, 8, 128, attention_scale}, {4096, 2048});
    for (int top_k : {2048, 0}) {
        a.m.top_k = top_k;
        a.run();
        compare(top_k ? "sparse FP8 vs original FP32" : "dense FP8 vs original FP32",
                a.out, a.oracle(), 2e-2f);
        compare("vs unpacked FP32", a.out, a.oracle(true), 5e-6f);
    }
}

void long_context() {
    // The final token dominates through its RoPE coordinate alone. Exercise
    // the last possible int32 index, a non-divisible split and both selectors.
    Sample a({1, 1, 129, 256, 1}, {max_seq_len, max_top_k});
    std::fill(a.q.begin(), a.q.end(), 0);
    std::fill(a.rope.begin(), a.rope.end(), 0);
    a.rope[0] = 1000;
    for (int n : {16384, max_seq_len}) {
        a.m.seq_len = n;
        a.pe[(n - 1) * d_rope] = 2.0f;
        std::fill_n(a.c.data() + (n - 1) * d_c, d_c, 0.75f);
        a.repack();
        std::iota(a.indices.begin(), a.indices.end(), n - max_top_k);
        for (int k : {0, max_top_k}) {
            a.m.top_k = k;
            a.run();
            check(std::all_of(a.out.begin(), a.out.end(),
                              [](float x) { return std::abs(x - 0.75f) < 1e-6f; }),
                  "lost the final token");
        }
        a.pe[(n - 1) * d_rope] = 0.0f;
    }
}

void metadata() {
    check(valid(Metadata{65536, 2048}) && !valid(Metadata{0, 0}) &&
          !valid(Metadata{65537, 0}) && !valid(Metadata{1, -1}) &&
          !valid(Metadata{1, 2049}), "metadata bounds");
    const Plan limit{8, 128, max_splits, 512, 1};
    check(workspace_floats(limit) == 8ull * 128 * max_splits * 514, "workspace size");
    check(!valid({9, 1, 1, 32, 1}) && !valid({1, 0, 1, 32, 1}) &&
          !valid({1, 1, 0, 32, 1}) && !valid({1, 1, 1, 96, 1}) &&
          !valid({1, 1, 1, 32, 0}), "plan bounds");
    Sample a({8, 128, 1, 32, 0.25f}, {1, 1});
    a.run();
    compare("max rows/heads", a.out, a.oracle(true), 1e-6f);
    auto invalid = [](auto fn) {
        try { fn(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid input accepted");
    };
    invalid([&] { split_fp8(a.p, a.m, a.query(), a.packed(), nullptr, a.work(), a.out.data()); });
    invalid([&] { partition(a.p, nullptr); });
    a.c[0] = std::numeric_limits<float>::infinity();
    invalid([&] { a.repack(); });
}

void allocations() {
    Sample a({2, 3, 8, 128, attention_scale}, {129, 73});
    const auto before = allocation_count();
    for (int top_k : {73, 0}) {
        a.m.top_k = top_k;
        a.run();
        split_fp32(a.p, a.m, a.query(), a.kv(), a.mask(), a.work(), a.out.data());
        absorbed_fp32(a.p, a.m, a.query(), a.kv(), a.mask(), a.out.data());
    }
    check(before == allocation_count(), "heap allocation on decode path");
}
} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    const Test cases[] = {
        {"fp8_codes", fp8_codes}, {"fp8_rounding", fp8_rounding}, {"cache_scales", cache_scales},
        {"explicit_absorbed", explicit_absorbed}, {"sparse_identity", sparse_identity},
        {"sparse_padding", sparse_padding}, {"split_k", split_k}, {"extreme_logits", extreme_logits},
        {"fp8_accuracy", fp8_accuracy}, {"long_context", long_context},
        {"metadata", metadata}, {"allocations", allocations}
    };
    try {
        for (const auto& test : cases) {
            if (argc == 2 && test.name == argv[1]) {
                test.run();
                return 0;
            }
        }
        std::fprintf(stderr, "expected a named CPU test\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    return 1;
}
