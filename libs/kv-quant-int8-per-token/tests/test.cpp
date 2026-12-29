// SPDX-License-Identifier: MIT
#include "kv_int8.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace kv_int8;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "test.cpp line %d failed %s\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI, Backend::Auto};

struct Random {
    std::uint32_t s = 0x728cb195;
    float uniform() {
        s = 1664525u * s + 1013904223u;
        return static_cast<float>(s >> 8) * 0x1p-24f;
    }
    float sample() {
        float sum = -6;
        for (int i = 0; i < 12; ++i) sum += uniform();
        return sum;
    }
};

template<class Row>
constexpr bool sym = std::is_same_v<Row, Sym<Row::dim>>;

template<class Row>
void pack(const float* x, Row& r, Backend b) {
    if constexpr (sym<Row>) pack_kv_int8_sym(x, r, b);
    else pack_kv_int8_asym(x, r, b);
}

template<class Row>
void unpack(const Row& r, float* x, Backend b) {
    if constexpr (sym<Row>) unpack_kv_int8_sym(r, x, b);
    else unpack_kv_int8_asym(r, x, b);
}

template<class Row>
float dot(const float* q, const Row& r, Backend b) {
    if constexpr (sym<Row>) return dot_q_f32_k_i8_sym(q, r, b);
    else return dot_q_f32_k_i8_asym(q, r, b);
}

template<class Row>
double base(const Row& row) {
    if constexpr (sym<Row>) return 0;
    else return row.zero_point;
}

template<class Row>
void parity() {
    constexpr auto D = Row::dim;
    static_assert(sizeof(Row) == D + (sym<Row> ? 4 : 8));
    Random rng;
    // Deliberately start one float past an aligned address.
    alignas(32) float input[D + 1], query[D + 1], decoded[D + 1], output[D + 1];
    float *x = input + 1, *q = query + 1, *y = decoded + 1, *out = output + 1;
    for (int n = 0; n < 100; ++n) {
        for (std::size_t i = 0; i < D; ++i) {
            x[i] = rng.sample() * (0.1f + n % 5) + (n % 9 - 4);
            q[i] = rng.sample();
        }
        Row ref;
        pack(x, ref, Backend::Scalar);
        for (Backend b : backends) {
            Row r;
            pack(x, r, b);
            CHECK(r.scale == ref.scale && base(r) == base(ref));
            CHECK(std::equal(r.data, r.data + D, ref.data));
            unpack(r, y, b);
            std::copy_n(q, D, out);
            const float w = n % 2 ? -0.75f : 0.31f;
            accum_v_i8(out, w, r, b);
            double expected = 0, magnitude = 0;
            for (std::size_t i = 0; i < D; ++i) {
                const double v = static_cast<double>(r.data[i]) * r.scale + base(r);
                CHECK(y[i] == static_cast<float>(v));
                CHECK(std::abs(x[i] - v) <= 0.5001 * r.scale + 1e-6);
                CHECK(std::abs(out[i] - (q[i] + w * v)) < 2e-6 * (1 + std::abs(v)));
                expected += q[i] * v;
                magnitude += std::abs(q[i] * v);
            }
            CHECK(std::abs(dot(q, r, b) - expected) < 2e-6 * (1 + magnitude));
            if constexpr (sym<Row>) {
                Row qr;
                pack(q, qr, b);
                int sum = 0;
                for (std::size_t i = 0; i < D; ++i) sum += qr.data[i] * r.data[i];
                CHECK(dot_q_i8_k_i8_sym(qr, r, b) == static_cast<float>(sum) * qr.scale * r.scale);
            }
        }
    }
    if constexpr (sym<Row>) {
        Row a{}, b{};
        a.scale = b.scale = 1;
        int sum = 0;
        for (std::size_t i = 0; i < D; ++i) {
            a.data[i] = i % 3 ? -128 : 127;
            b.data[i] = i % 5 ? -128 : 127;
            sum += a.data[i] * b.data[i];
        }
        for (auto target : backends) CHECK(dot_q_i8_k_i8_sym(a, b, target) == static_cast<float>(sum));
    }
}

template<class Row>
void edge_cases() {
    constexpr auto D = Row::dim;
    constexpr auto tiny = std::numeric_limits<float>::denorm_min();
    constexpr auto huge = std::numeric_limits<float>::max();
    float x[D], y[D], out[D], q[D]{};
    for (auto b : backends) {
        // Endpoints force unit scale. Exact half-steps round to even.
        const float origin = sym<Row> ? 0.0f : 1.0f;
        std::fill_n(x, D, origin);
        x[0] = sym<Row> ? -127.0f : 1.0f;
        x[1] = sym<Row> ? 127.0f : 256.0f;
        x[2] = origin + 0.5f;
        x[3] = origin + 1.5f;
        x[4] = origin + 2.5f;
        Row rounded;
        pack(x, rounded, b);
        CHECK(rounded.scale == 1 && base(rounded) == origin);
        CHECK(rounded.data[0] == (sym<Row> ? -127 : 0));
        CHECK(rounded.data[1] == (sym<Row> ? 127 : 255));
        CHECK(rounded.data[2] == 0 && rounded.data[3] == 2 && rounded.data[4] == 2);

        for (float value : {0.0f, -7.75f, 3.0f, 1e12f, tiny, huge, -huge}) {
            std::fill_n(x, D, value);
            Row r;
            pack(x, r, b);
            CHECK(r.scale > 0 && std::isfinite(r.scale));
            unpack(r, y, b);
            for (auto v : y) {
                CHECK(std::isfinite(v));
                CHECK(std::abs(v - value) <= std::abs(value) * 1e-6f + tiny);
            }
            CHECK(dot(q, r, b) == 0);
            attention_decode_i8(q, &r, &r, 1, out, 1, b);
            CHECK(std::equal(y, y + D, out));
            if (value == 0) for (auto code : r.data) CHECK(code == 0);
        }
        for (float range : {1e8f, tiny * 77, huge}) {
            std::fill_n(x, D, 0.0f);
            x[D - 1] = range;
            x[13] = -range;
            Row r;
            pack(x, r, b);
            unpack(r, y, b);
            CHECK(std::isfinite(r.scale) && r.scale > 0);
            for (std::size_t i = 0; i < D; ++i) {
                CHECK(std::isfinite(y[i]));
                CHECK(std::abs(y[i] - x[i]) <= 0.501 * r.scale + tiny);
            }
        }
        // A single outlier must not contaminate unrelated heads or tokens.
        Row spike[2];
        std::fill_n(x, D, 0.0f);
        pack(x, spike[0], b);
        x[D - 1] = 1e12f;
        pack(x, spike[1], b);
        q[D - 1] = 1;
        attention_decode_i8(q, spike, spike, 2, out, 1, b);
        for (std::size_t i = 0; i + 1 < D; ++i) CHECK(out[i] == 0);
        CHECK(std::abs(out[D - 1] - x[D - 1]) < 1e6f);
        CHECK(spike[0].scale == 1 && spike[0].data[D - 1] == 0);
        q[D - 1] = 0;

        // Large score gaps exercise both directions of online rescaling.
        Row keys[3], values[3];
        q[0] = 1;
        for (int i = 0; i < 3; ++i) {
            std::fill_n(x, D, i == 1 ? 1e7f : -1e7f);
            pack(x, keys[i], b);
            std::fill_n(x, D, static_cast<float>(i * i));
            pack(x, values[i], b);
        }
        attention_decode_i8(q, keys, values, 3, out, 1, b);
        for (auto v : out) CHECK(std::abs(v - 1.0f) < 1e-6f);
        attention_decode_i8(q, keys, values, 3, out, 0, b);
        for (auto v : out) CHECK(std::abs(v - 5.0f / 3.0f) < 1e-6f);
        attention_decode_i8<Row>(nullptr, nullptr, nullptr, 0, out, 1, b);
        for (auto v : out) CHECK(v == 0);
        q[0] = 0;
    }
}

template<class Row>
void attention() {
    constexpr auto D = Row::dim;
    constexpr std::size_t count = 1024;
    Random rng;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::array<float, D> q, out, scalar;
    for (float& v : q) v = rng.sample();
    std::vector<Row> keys(count), values(count);
    std::vector<float> k(count * D), v(count * D);
    std::vector<double> scores(count);
    for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < D; ++j) {
            const auto t = i * D + j;
            k[t] = rng.sample();
            v[t] = rng.sample();
            scores[i] += static_cast<double>(q[j]) * k[t];
        }
        scores[i] *= scale;
        pack(k.data() + i * D, keys[i], Backend::Auto);
        pack(v.data() + i * D, values[i], Backend::Auto);
    }
    // Independent two-pass softmax with FP32 inputs and double reductions.
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double denom = 0;
    std::array<double, D> ref{};
    for (std::size_t i = 0; i < count; ++i) {
        const double w = std::exp(scores[i] - maximum);
        denom += w;
        for (std::size_t j = 0; j < D; ++j) ref[j] += v[i * D + j] * w;
    }
    for (double& x : ref) x /= denom;
    double worst = 1.0;
    for (auto b : backends) {
        attention_decode_i8(q.data(), keys.data(), values.data(), count, out.data(), scale, b);
        if (b == Backend::Scalar) scalar = out;
        double xy = 0, xx = 0, yy = 0;
        for (std::size_t j = 0; j < D; ++j) {
            CHECK(std::abs(out[j] - scalar[j]) < 3e-6);
            xy += ref[j] * out[j];
            xx += ref[j] * ref[j];
            yy += static_cast<double>(out[j]) * out[j];
        }
        const double cosine = xy / std::sqrt(xx * yy);
        CHECK(cosine > 0.9995);
        CHECK(std::abs(std::sqrt(yy / xx) - 1) < 0.01);
        worst = std::min(worst, cosine);
    }
    std::printf("%s D=%zu min cosine %.8f\n", sym<Row> ? "sym" : "asym", D, worst);
}

template<class Row>
void run(std::string_view suite) {
    if (suite == "parity") parity<Row>();
    else if (suite == "edge_cases") edge_cases<Row>();
    else if (suite == "attention") attention<Row>();
    else std::exit(EXIT_FAILURE);
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    CHECK(is_supported(Backend::Auto) && is_supported(Backend::Scalar));
    CHECK(is_supported(best_backend()));
    std::printf("AVX2 + FMA %d, AVX-VNNI %d\n", is_supported(Backend::AVX2), is_supported(Backend::AVXVNNI));
    run<Sym<64>>(argv[1]);
    run<Asym<64>>(argv[1]);
    run<Sym<128>>(argv[1]);
    run<Asym<128>>(argv[1]);
    run<Sym<192>>(argv[1]);
    run<Asym<192>>(argv[1]);
    run<Sym<256>>(argv[1]);
    run<Asym<256>>(argv[1]);
}
