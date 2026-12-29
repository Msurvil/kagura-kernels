// SPDX-License-Identifier: MIT
#include "../support/samples.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {

using namespace mla;
using std::size_t;
using Vector = std::vector<float>;

[[noreturn]] void fail(const char* expression, int line) {
    std::fprintf(stderr, "Line %d failed: %s\n", line, expression);
    std::exit(EXIT_FAILURE);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

float compare(const Shape& s, const Vector& a, const Vector& b, float tolerance = 1e-4f) {
    CHECK(a.size() == b.size());
    const float error = samples::max_error(a, b);
    if (!(error < tolerance)) {
        std::fprintf(stderr, "H=%zu C=%zu R=%zu K=%zu V=%zu T=%zu error=%g limit=%g\n",
                     s.n_heads, s.d_c, s.d_rope, s.d_nope, s.d_v, s.seq_len, error, tolerance);
        fail("max absolute error", __LINE__);
    }
    return error;
}

Vector run(const Shape& s, const Inputs& in, Backend backend, bool reference) {
    const auto bytes = mla_scratch_bytes(s);
    std::vector<std::byte> storage(bytes + 2, std::byte{0xff});
    auto scratch = std::span(storage).subspan(1, bytes);
    Vector y(s.n_heads * s.d_v, std::numeric_limits<float>::quiet_NaN());
    const auto decode = reference ? mla_decode_explicit : mla_decode;
    CHECK(decode(s, in, y, scratch, backend) == Status::Success);
    CHECK(storage.front() == std::byte{0xff} && storage.back() == std::byte{0xff});
    return y;
}

// Independent oracle for small shapes. Compute full logits and values in
// double precision, then perform a separate, max-subtracted softmax pass.
Vector oracle(const Shape& s, const samples::Data& d, double scale = 0.0) {
    const auto [heads, c, r, k, v, tokens] = s;
    if (scale == 0.0) scale = 1.0 / std::sqrt(static_cast<double>(k + r));
    Vector y(heads * v);
    std::vector<double> scores(tokens), values(tokens * v);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t t = 0; t < tokens; ++t) {
            auto project = [&](const Vector& weights, size_t row) {
                double value = 0.0;
                for (size_t j = 0; j < c; ++j) {
                    value += static_cast<double>(weights[row * c + j]) * d.latent[t * c + j];
                }
                return value;
            };
            double score = 0.0;
            for (size_t i = 0; i < k; ++i) {
                score += d.q[h * k + i] * project(d.uk, h * k + i);
            }
            for (size_t i = 0; i < r; ++i) {
                score += static_cast<double>(d.pe[h * r + i]) * d.rope[t * r + i];
            }
            scores[t] = score * scale;
            for (size_t i = 0; i < v; ++i) values[t * v + i] = project(d.uv, h * v + i);
        }
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        for (double& score : scores) {
            score = std::exp(score - maximum);
            sum += score;
        }
        for (size_t i = 0; i < v; ++i) {
            double result = 0.0;
            for (size_t t = 0; t < tokens; ++t) result += scores[t] * values[t * v + i];
            y[h * v + i] = static_cast<float>(result / sum);
        }
    }
    return y;
}

void equivalence() {
    float worst_scalar = 0.0f, worst_avx = 0.0f, worst_parity = 0.0f;
    size_t cases = 0;
    for (size_t heads : {4u, 16u, 32u}) {
        for (size_t c : {64u, 512u}) {
            for (size_t r : {32u, 64u}) {
                Shape s{heads, c, r, 128, 128, 2048};
                samples::Data data(s);
                const auto in = data.inputs();
                for (size_t tokens : {1u, 17u, 128u, 2048u}) {
                    s.seq_len = tokens;
                    const auto ref = run(s, in, Backend::Scalar, true);
                    const auto abs = run(s, in, Backend::Scalar, false);
                    worst_scalar = std::max(worst_scalar, compare(s, ref, abs));
                    if (avx2_available()) {
                        const auto ref8 = run(s, in, Backend::AVX2, true);
                        const auto abs8 = run(s, in, Backend::AVX2, false);
                        worst_avx = std::max(worst_avx, compare(s, ref8, abs8));
                        worst_parity = std::max({worst_parity, compare(s, ref, ref8),
                                                 compare(s, abs, abs8), compare(s, ref, abs8)});
                    }
                    ++cases;
                }
            }
        }
    }
    CHECK(cases == 48);
    std::printf("%zu FP32 shapes, max abs error scalar=%g", cases, worst_scalar);
    if (avx2_available()) std::printf(" AVX2=%g cross-backend=%g", worst_avx, worst_parity);
    else std::printf(" (AVX2 unavailable)");
    std::puts("");
}

void conversions() {
    CHECK(float_to_fp16(1.0f) == 0x3c00);
    CHECK(float_to_fp16(-0.0f) == 0x8000);
    CHECK(float_to_fp16(0x1p-25f) == 0);
    CHECK(float_to_fp16(0x1.8p-24f) == 2);
    CHECK(float_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(float_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(float_to_fp16(65520.0f) == 0x7c00);
    CHECK(float_to_bf16(1.0f + 0x1p-8f) == 0x3f80);
    CHECK(float_to_bf16(1.0f + 3 * 0x1p-8f) == 0x3f82);
    CHECK(float_to_bf16(std::bit_cast<float>(0x7f800001u)) == 0x7fc0);
    for (unsigned i = 0; i < 65536; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const float half = fp16_to_float(bits);
        const float bfloat = bf16_to_float(bits);
        CHECK(float_to_fp16(half) == (std::isnan(half) ? i | 0x200u : i));
        CHECK(float_to_bf16(bfloat) == (std::isnan(bfloat) ? i | 0x40u : i));
    }
}

void precision() {
    conversions();
    for (auto type : {CacheType::FP16, CacheType::BF16}) {
        float worst_decode = 0.0f, worst_quant = 0.0f;
        for (Shape s : {Shape{4, 67, 35, 13, 11, 17}, Shape{16, 64, 32, 32, 48, 128},
                        Shape{32, 512, 64, 128, 128, 17}, Shape{4, 64, 64, 16, 12, 2048}}) {
            samples::Data d(s, 131);
            const auto fp32 = run(s, d.inputs(), Backend::Scalar, true);
            const auto packed = d.inputs(type);
            const auto widen = type == CacheType::FP16 ? fp16_to_float : bf16_to_float;
            std::transform(d.latent16.begin(), d.latent16.end(), d.latent.begin(), widen);
            std::transform(d.rope16.begin(), d.rope16.end(), d.rope.begin(), widen);
            const auto expected = run(s, d.inputs(), Backend::Scalar, true);
            const float budget = type == CacheType::FP16 ? 0.002f : 0.015f;
            for (auto backend : {Backend::Scalar, Backend::AVX2}) {
                if (backend == Backend::AVX2 && !avx2_available()) continue;
                const auto y = run(s, packed, backend, false);
                const auto ref = run(s, packed, backend, true);
                worst_decode = std::max({worst_decode, compare(s, expected, y),
                                         compare(s, expected, ref), compare(s, ref, y)});
                worst_quant = std::max(worst_quant, compare(s, fp32, y, budget));
            }
        }
        std::printf("%s max abs error vs widened=%g vs original=%g\n",
                    type == CacheType::FP16 ? "FP16" : "BF16", worst_decode, worst_quant);
    }
}

void check_oracle(const Shape& s, samples::Data& data, float scale) {
    auto in = data.inputs();
    in.scale = scale;
    const Vector expected = oracle(s, data, scale);
    for (bool reference : {false, true}) {
        const auto scalar = run(s, in, Backend::Scalar, reference);
        compare(s, expected, scalar);
        const auto selected = run(s, in, Backend::Auto, reference);
        compare(s, expected, selected);
        if (avx2_available()) {
            const auto avx = run(s, in, Backend::AVX2, reference);
            CHECK(selected == avx);
        } else {
            CHECK(selected == scalar);
        }
    }
}

void contracts() {
    // Odd tails on both sides of an AVX register and scratch dominated by K+V.
    for (Shape s : {Shape{3, 41, 15, 9, 17, 31}, Shape{1, 3, 2, 35, 83, 5},
                    Shape{2, 8, 8, 8, 8, 1}}) {
        samples::Data d(s);
        check_oracle(s, d, 0.0f);
        check_oracle(s, d, 0.37f);
    }

    // Large logits, adjacent maxima, ties, and negligible old/new contributions.
    const Shape tiny{1, 1, 1, 1, 1, 6};
    samples::Data extremes(tiny);
    extremes.q = {0.0f};
    extremes.pe = {1.0f};
    extremes.uv = {1.0f};
    extremes.latent = {3, 7, 2, -4, 1, 8};
    extremes.rope = {-1001, -1000, 1000, 1001, 1001, -1000};
    check_oracle(tiny, extremes, 1.0f);
    extremes.pe = {0.0f};
    check_oracle(tiny, extremes, 1.0f);

    Shape s{2, 13, 9, 7, 5, 3};
    const auto bytes = mla_scratch_bytes(s);
    auto longer = s;
    longer.seq_len = 16384;
    CHECK(bytes && mla_scratch_bytes(longer) == bytes);
    for (auto field : {&Shape::n_heads, &Shape::d_c, &Shape::d_rope,
                       &Shape::d_nope, &Shape::d_v, &Shape::seq_len}) {
        auto bad = s;
        bad.*field = 0;
        CHECK(mla_scratch_bytes(bad) == 0);
        bad.*field = std::numeric_limits<size_t>::max();
        CHECK(mla_scratch_bytes(bad) == 0);
    }
    samples::Data d(s);
    const auto in = d.inputs();
    std::vector<std::byte> work(bytes);
    const Vector sentinel(s.n_heads * s.d_v, -88.0f);
    Vector out = sentinel;
    for (auto decode : {mla_decode, mla_decode_explicit}) {
        CHECK(decode({}, in, out, work, Backend::Scalar) == Status::InvalidArgument);
        CHECK(decode(s, in, out, std::span(work).first(bytes - 1), Backend::Auto)
              == Status::InsufficientScratch);
        CHECK(decode(s, in, std::span(out).subspan(1), work, Backend::Auto)
              == Status::InvalidArgument);
        for (auto field : {&Inputs::q_nope, &Inputs::q_pe, &Inputs::w_uk, &Inputs::w_uv}) {
            auto bad = in;
            bad.*field = (bad.*field).subspan(1);
            CHECK(decode(s, bad, out, work, Backend::Auto) == Status::InvalidArgument);
        }
        for (auto field : {&Inputs::c_kv, &Inputs::k_pe}) {
            auto bad = in;
            bad.*field = (bad.*field).subspan(1);
            CHECK(decode(s, bad, out, work, Backend::Auto) == Status::InvalidArgument);
        }
        auto bad = in;
        bad.scale = std::numeric_limits<float>::infinity();
        CHECK(decode(s, bad, out, work, Backend::Auto) == Status::InvalidArgument);
        bad = in;
        bad.cache_type = static_cast<CacheType>(99);
        CHECK(decode(s, bad, out, work, Backend::Auto) == Status::InvalidArgument);
        CHECK(decode(s, in, out, work, static_cast<Backend>(99)) == Status::UnsupportedBackend);
        if (!avx2_available()) {
            CHECK(decode(s, in, out, work, Backend::AVX2) == Status::UnsupportedBackend);
        }
        CHECK(out == sentinel);
    }
    std::printf("Oracle, scratch and dispatch checks passed (Auto=%s)\n",
                avx2_available() ? "AVX2" : "Scalar");
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite = argv[1];
    if (suite == "equivalence") equivalence();
    else if (suite == "precision") precision();
    else if (suite == "contracts") contracts();
    else return EXIT_FAILURE;
}
