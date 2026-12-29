// SPDX-License-Identifier: MIT
#include <k8v4/k8v4.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <source_location>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace k8v4;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (false)

constexpr Backend scalar = Backend::Scalar;
constexpr Backend simd = Backend::AVX2;
constexpr std::size_t dims[] = {64, 128, 192, 256};

static_assert(sizeof(BlockK8) == 34 && offsetof(BlockK8, scale) == 0 && offsetof(BlockK8, qs) == 2);
static_assert(sizeof(BlockV4) == 20 && offsetof(BlockV4, scale) == 0 &&
              offsetof(BlockV4, min_val) == 2 && offsetof(BlockV4, qs) == 4);
static_assert(std::is_trivially_copyable_v<BlockK8> && std::is_trivially_copyable_v<BlockV4>);

struct Samples {
    std::mt19937 rng{123456};
    float uniform() { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f; }
    void fill(std::span<float> x) {
        for (float& v : x) v = uniform() + uniform() + uniform();  // unit variance
    }
};

void check_close(std::span<const float> a, std::span<const float> b, float tol,
                 std::source_location site = std::source_location::current()) {
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(std::abs(a[i] - b[i]) <= tol)) {
            std::fprintf(stderr, "line %u, index %zu: %.9g vs %.9g (tolerance %.9g)\n",
                         site.line(), i, a[i], b[i], tol);
            std::exit(1);
        }
    }
}

void format() {
    CHECK(resolve_backend(scalar) == scalar);
    CHECK(resolve_backend() == resolve_backend(simd));
    std::array<float, 32> x{}, y{};
    std::array<BlockK8, 1> k{};
    std::array<BlockV4, 1> v{};
    for (const auto backend : {scalar, simd}) {
        for (int j = 0; j < 32; ++j) x[static_cast<std::size_t>(j)] = static_cast<float>(j % 16 - 8);
        CHECK(pack_v4(x, v, backend));
        CHECK(v[0].min_val == 0xc800 && v[0].scale == 0x3c00);
        for (int j = 0; j < 16; ++j) CHECK(v[0].qs[j] == 0x10 + 0x22 * (j % 8));
        CHECK(unpack_v4(v, y, backend) && x == y);

        x[0] = -127.0f;
        x[31] = 127.0f;
        CHECK(pack_k8(x, k, backend));
        CHECK(k[0].scale == 0x3c00);
        for (std::size_t j = 0; j < x.size(); ++j) CHECK(k[0].qs[j] == x[j]);
        CHECK(unpack_k8(k, y, backend) && x == y);

        // Exercise every finite positive binary16 magnitude as a constant V block.
        for (unsigned h = 0; h < 0x7c00; ++h) {
            const int e = static_cast<int>(h >> 10);
            const float fraction = static_cast<float>(h & 1023) + (e == 0 ? 0.0f : 1024.0f);
            const float value = std::ldexp(fraction, std::max(e, 1) - 25);
            x.fill(value);
            CHECK(pack_v4(x, v, backend) && v[0].min_val == h && v[0].scale == 0);
            CHECK(unpack_v4(v, y, backend) && x == y);
        }
        x.fill(1.0f + 0x1p-11f);
        CHECK(pack_v4(x, v, backend) && v[0].min_val == 0x3c00);
        x.fill(1.0f + 3 * 0x1p-11f);
        CHECK(pack_v4(x, v, backend) && v[0].min_val == 0x3c02);
        x.fill(-0x1p-25f);
        CHECK(pack_v4(x, v, backend) && v[0].min_val == 0x8000);
    }

    const auto short_x = std::span(x).first(31);
    const auto before = x;
    CHECK(!pack_k8(short_x, k) && !pack_v4(short_x, v));
    CHECK(!unpack_k8(k, short_x) && !unpack_v4(v, short_x));
    CHECK(!accum_v4(v, 1, short_x) && std::isnan(dot_q_k8(short_x, k)));
    CHECK(!attention_decode_k8v4(y, k, {}, x));
    CHECK(!attention_decode_k8v4(y, k, v, short_x));
    CHECK(!attention_decode_k8v4({}, {}, {}, {}));
    std::array<float, 64> q{}, out{};
    CHECK(!attention_decode_k8v4(q, k, v, out));
    CHECK(x == before);
    CHECK(dot_q_k8({}, {}) == 0 && accum_v4({}, 1, {}));
    CHECK(attention_decode_k8v4(y, {}, {}, x));
    for (float f : x) CHECK(f == 0);
}

void parity() {
    std::printf("AVX2 request resolved to %s\n", resolve_backend(simd) == simd ? "AVX2" : "Scalar");
    Samples samples;
    for (const auto d : dims) {
        // Offset float spans by one element to exercise unaligned loads.
        std::vector<float> data(d + 1), query(d + 1), a(d + 1), b(d + 1);
        const auto x = std::span(data).subspan(1);
        const auto q = std::span(query).subspan(1);
        const auto y = std::span(a).subspan(1);
        const auto z = std::span(b).subspan(1);
        std::vector<BlockK8> k(d / block_size), kv(k.size());
        std::vector<BlockV4> v(k.size()), vv(k.size());
        for (int trial = 0; trial < 100; ++trial) {
            samples.fill(x);
            samples.fill(q);
            const float magnitude = std::ldexp(1.0f, trial % 31 - 17);
            for (auto& f : x) f *= magnitude;
            CHECK(pack_k8(x, k, scalar) && pack_k8(x, kv, simd));
            CHECK(pack_v4(x, v, scalar) && pack_v4(x, vv, simd));
            CHECK(std::memcmp(k.data(), kv.data(), k.size() * sizeof(BlockK8)) == 0);
            CHECK(std::memcmp(v.data(), vv.data(), v.size() * sizeof(BlockV4)) == 0);
            CHECK(unpack_k8(k, y, scalar) && unpack_k8(k, z, simd));
            check_close(y, z, 0);
            check_close(y, x, magnitude * 0.013f + 0x1p-24f);
            double ref = 0;
            for (std::size_t j = 0; j < d; ++j) ref += static_cast<double>(q[j]) * y[j];
            for (const auto backend : {scalar, simd})
                CHECK(std::abs(dot_q_k8(q, k, backend) - ref) < magnitude * 0.0001);
            CHECK(unpack_v4(v, y, scalar) && unpack_v4(v, z, simd));
            check_close(y, z, 0);
            check_close(y, x, magnitude * 0.201f + 0x1p-24f);
            constexpr float weight = -0.37f;
            for (std::size_t j = 0; j < d; ++j) x[j] = q[j] + weight * y[j];
            std::copy(q.begin(), q.end(), y.begin());
            std::copy(q.begin(), q.end(), z.begin());
            CHECK(accum_v4(v, weight, y, scalar) && accum_v4(v, weight, z, simd));
            const float tol = (magnitude + 1.0f) * 3e-7f;
            check_close(x, y, tol);
            check_close(x, z, tol);
        }
    }
}

// Independent two-pass softmax with double intermediates over FP32 vectors.
std::vector<float> reference(std::span<const float> q, std::span<const float> k,
                             std::span<const float> v) {
    const auto d = q.size();
    std::vector<double> scores(k.size() / d);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        for (std::size_t j = 0; j < d; ++j)
            scores[i] += static_cast<double>(q[j]) * k[i * d + j];
        scores[i] /= std::sqrt(static_cast<double>(d));
    }
    const auto peak = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (double& s : scores) sum += (s = std::exp(s - peak));
    std::vector<float> out(d);
    for (std::size_t j = 0; j < d; ++j) {
        double value = 0;
        for (std::size_t i = 0; i < scores.size(); ++i) value += scores[i] * v[i * d + j];
        out[j] = static_cast<float>(value / sum);
    }
    return out;
}

void attention() {
    Samples samples;
    constexpr std::size_t tokens = 1024;
    for (const auto d : dims) {
        std::vector<float> q(d), k(d * tokens), v(k.size()), a(d), b(d);
        samples.fill(q);
        samples.fill(k);
        samples.fill(v);
        const auto original = reference(q, k, v);
        std::vector<BlockK8> keys(k.size() / block_size);
        std::vector<BlockV4> values(keys.size());
        CHECK(pack_k8(k, keys) && pack_v4(v, values));
        CHECK(unpack_k8(keys, k) && unpack_v4(values, v));
        const auto packed = reference(q, k, v);
        CHECK(attention_decode_k8v4(q, keys, values, a, scalar));
        CHECK(attention_decode_k8v4(q, keys, values, b, simd));
        check_close(a, packed, 2e-6f);
        check_close(b, packed, 2e-6f);
        check_close(a, b, 2e-6f);

        double xy = 0, xx = 0, yy = 0, max_err = 0;
        for (std::size_t j = 0; j < d; ++j) {
            const double x = original[j], y = b[j];
            xy += x * y;
            xx += x * x;
            yy += y * y;
            max_err = std::max(max_err, std::abs(x - y));
        }
        const double cosine = xy / std::sqrt(xx * yy);
        std::printf("D=%zu seq=%zu cosine=%.7f max_abs=%.7f\n", d, tokens, cosine, max_err);
        CHECK(cosine > 0.99 && max_err < 0.025);
    }
}

void extremes() {
    for (const auto backend : {scalar, simd}) {
        std::array<float, 32> q{}, out{};
        std::array<float, 96> x{}, y{};
        std::array<BlockK8, 3> k{};
        std::array<BlockV4, 3> v{};
        CHECK(pack_k8(x, k, backend) && pack_v4(x, v, backend));
        out.fill(99);
        CHECK(attention_decode_k8v4(q, k, v, out, backend));
        for (float f : out) CHECK(f == 0);
        CHECK(k[0].scale == 0 && v[0].scale == 0 && v[0].min_val == 0);
        CHECK(unpack_k8(k, y, backend) && x == y);
        CHECK(unpack_v4(v, y, backend) && x == y);

        // A nearest-rounded subnormal step would clip the maximum.
        x[0] = -0x1.1p-16f;
        CHECK(pack_k8(x, k, backend) && k[0].scale == 3);
        CHECK(unpack_k8(k, y, backend) && std::abs(x[0] - y[0]) <= 0x1.8p-24f);
        x[0] = std::numeric_limits<float>::max();
        x[31] = -x[0];
        x[32] = 65504;
        x[64] = -65504;
        std::feclearexcept(FE_ALL_EXCEPT);
        CHECK(pack_k8(x, k, backend) && pack_v4(x, v, backend));
        CHECK(unpack_k8(k, y, backend));
        for (float f : y) CHECK(std::isfinite(f));
        CHECK(y[0] > 0 && y[31] < 0 && std::abs(y[32] - x[32]) < 32);
        CHECK(unpack_v4(v, y, backend));
        for (float f : y) CHECK(std::isfinite(f));
        CHECK(y[0] > 0 && y[31] < 0 && std::abs(y[64] - x[64]) < 32);
        CHECK(std::fetestexcept(FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO) == 0);

        // Large increasing scores should select the last token without exp overflow.
        x.fill(0);
        x[0] = -60000;
        x[32] = 100;
        x[64] = 60000;
        CHECK(pack_k8(x, k, backend));
        std::fill_n(x.data(), 32, -5.0f);
        std::fill_n(x.data() + 32, 32, 2.0f);
        std::fill_n(x.data() + 64, 32, 9.0f);
        CHECK(pack_v4(x, v, backend));
        q[0] = 100;
        CHECK(attention_decode_k8v4(q, k, v, out, backend));
        for (float f : out) CHECK(f == 9);
        q.fill(0);
        CHECK(attention_decode_k8v4(q, k, v, out, backend));
        for (float f : out) CHECK(f == 2);
        CHECK(attention_decode_k8v4(q, std::span(k).first(1), std::span(v).first(1), out, backend));
        for (float f : out) CHECK(f == -5);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view test = argv[1];
    if (test == "format") format();
    else if (test == "parity") parity();
    else if (test == "attention") attention();
    else if (test == "extremes") extremes();
    else return 1;
}
