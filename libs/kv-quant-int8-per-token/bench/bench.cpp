// SPDX-License-Identifier: MIT
#include "baseline.hpp"
#include "cpu.hpp"
#include "kv_int8.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace {
using namespace bench;
using namespace kv_int8;
using Vector = std::array<float, D>;
constexpr float scale = 0.08838834764831844f; // 1 / sqrt(128)

// Portable binary16 conversion for finite benchmark inputs in [-1.7, 1.7].
// Work in units of the last half-precision bit, including subnormals.
std::uint16_t to_half(float x) {
    const int sign = std::signbit(x) ? 0x8000 : 0;
    int exponent;
    const float fraction = std::frexp(std::abs(x), &exponent);
    if (fraction == 0 || exponent < -13) {
        const auto subnormal = static_cast<int>(std::nearbyint(std::ldexp(std::abs(x), 24)));
        return static_cast<std::uint16_t>(sign + subnormal);
    }
    const int sig = static_cast<int>(std::nearbyint(fraction * 2048));
    return static_cast<std::uint16_t>(sign + (exponent + 13) * 1024 + sig);
}

float from_half(std::uint16_t h) {
    const int exp = (h >> 10) & 31;
    const int sig = (h & 1023) + (exp ? 1024 : 0);
    const float value = std::ldexp(static_cast<float>(sig), std::max(1, exp) - 25);
    return h & 0x8000 ? -value : value;
}

template<class Row>
struct Portable {
    static void pack(const float* x, Row& r) noexcept {
        if constexpr (std::is_same_v<Row, F32>) std::copy_n(x, D, r.data);
        else for (std::size_t i = 0; i < D; ++i) r.data[i] = to_half(x[i]);
    }

    static float load(const Row& r, std::size_t i) noexcept {
        if constexpr (std::is_same_v<Row, F32>) return r.data[i];
        else return from_half(r.data[i]);
    }

    static float dot(const float* q, const Row& k) noexcept {
        float sum = 0;
        for (std::size_t i = 0; i < D; ++i) sum += q[i] * load(k, i);
        return sum;
    }

    static void accum(float* out, float w, const Row& v) noexcept {
        for (std::size_t i = 0; i < D; ++i) out[i] += w * load(v, i);
    }
};

// Keep all timings on the public auto-dispatched INT8 path.
template<class Row>
struct Packed {
    static void pack(const float* x, Row& r) {
        if constexpr (std::is_same_v<Row, Sym<D>>) pack_kv_int8_sym(x, r);
        else pack_kv_int8_asym(x, r);
    }
    static float dot(const float* q, const Row& k) {
        if constexpr (std::is_same_v<Row, Sym<D>>) return dot_q_f32_k_i8_sym(q, k);
        else return dot_q_f32_k_i8_asym(q, k);
    }
    static void accum(float* out, float w, const Row& v) { accum_v_i8(out, w, v); }
    static void decode(const float* q, const Row* k, const Row* v, std::size_t n, float* out, float s) {
        attention_decode_i8(q, k, v, n, out, s);
    }
};

volatile float sink;

template<class Fn>
double measure(Fn fn) {
    using Clock = std::chrono::steady_clock;
    auto batch = [&](int reps) {
        const auto start = Clock::now();
        for (int i = 0; i < reps; ++i) sink = fn();
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    int reps = 1;
    while (batch(reps) < 0.004) reps *= 2;
    std::array<double, 7> samples;
    for (double& seconds : samples) seconds = batch(reps) / reps;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Input {
    Vector query;
    std::vector<Vector> k, v;

    explicit Input(std::size_t n) : k(n), v(n) {
        std::uint32_t state = 42;
        auto fill = [&](Vector& row) {
            for (float& x : row) {
                state = 1664525u * state + 1013904223u;
                x = (static_cast<float>(state >> 8) * 0x1p-24f - 0.5f) * 3.4f;
            }
        };
        fill(query);
        for (auto& r : k) fill(r);
        for (auto& r : v) fill(r);
    }
};

struct Result {
    const char* name;
    std::size_t row_bytes;
    double seconds[4];
    Vector decoded;
};

template<class Row, class Ops>
Result run(const char* name, const Input& input, const Ops& ops) {
    const auto n = input.k.size();
    const auto* q = input.query.data();
    std::vector<Row> k(n), v(n);
    for (std::size_t i = 0; i < n; ++i) ops.pack(input.v[i].data(), v[i]);
    Vector out{};
    const double pack = measure([&] {
        for (std::size_t i = 0; i < n; ++i) ops.pack(input.k[i].data(), k[i]);
        return static_cast<float>(k.back().data[D - 1]);
    });
    const double dot = measure([&] {
        float sum = 0;
        for (const Row& key : k) sum += ops.dot(q, key);
        return sum;
    });
    const double accum = measure([&] {
        out.fill(0);
        const float w = 1.0f / static_cast<float>(n);
        for (const Row& value : v) ops.accum(out.data(), w, value);
        return out[0];
    });
    const double decode = measure([&] {
        ops.decode(q, k.data(), v.data(), n, out.data(), scale);
        return out[0];
    });
    return {name, sizeof(Row), {pack, dot, accum, decode}, out};
}

void report(std::size_t n, const std::array<Result, 4>& results) {
    for (const auto& r : results) {
        double aa = 0, ab = 0, bb = 0;
        for (std::size_t i = 0; i < D; ++i) {
            const double a = results[0].decoded[i], b = r.decoded[i];
            aa += a * a;
            ab += a * b;
            bb += b * b;
        }
        if (!(ab / std::sqrt(aa * bb) > 0.9995)) {
            std::fprintf(stderr, "Decode check failed for %s at %zu tokens\n", r.name, n);
            std::exit(EXIT_FAILURE);
        }
    }
    constexpr const char* ops[]{"pack", "K-dot", "V-accum", "decode"};
    for (int i = 0; i < 4; ++i) {
        for (const auto& r : results) {
            const double t = r.seconds[i];
            std::size_t bytes = r.row_bytes;
            if (i == 0) bytes += sizeof(Vector);
            if (i == 3) bytes *= 2;
            std::printf("%6zu  %-7s  %-5s  %9.2f  %7.2f  %6.2f  %6.2f\n",
                        n, ops[i], r.name, t * 1e6, static_cast<double>(bytes * n) / (1e9 * t),
                        results[0].seconds[i] / t, results[1].seconds[i] / t);
        }
    }
}
} // namespace

int main() {
    auto fp32 = baseline<F32, Portable<F32>>();
    auto fp16 = baseline<F16, Portable<F16>>();
    bool hardware_half = false;
#ifdef KV_HAVE_F16C
    const auto cpu = kv_int8::detail::detect_cpu();
    if (cpu.avx2_fma && cpu.f16c) {
        fp32 = avx_f32;
        fp16 = avx_f16;
        hardware_half = true;
    }
#endif
    std::printf("D=128, INT8 %s, float baselines %s, median of 7 batches\n",
                is_supported(Backend::AVX2) ? "AVX2/FMA" : "scalar",
                hardware_half ? "AVX2/FMA/F16C" : "portable");
    std::puts("tokens  kernel   type          us     GB/s   xFP32   xFP16");
    for (std::size_t n : {1024u, 8192u, 32768u}) {
        const Input input(n);
        report(n, {run<F32>("fp32", input, fp32), run<F16>("fp16", input, fp16),
                   run<Sym<D>>("sym", input, Packed<Sym<D>>{}),
                   run<Asym<D>>("asym", input, Packed<Asym<D>>{})});
    }
    return 0;
}
