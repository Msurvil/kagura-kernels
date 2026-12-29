// SPDX-License-Identifier: MIT
#include "decode.hpp"
#include "fp16.hpp"
#include "half.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef K8V4_AVX2
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace fp16 {
namespace {

void pack(const float* x, Block* dst, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        for (auto& h : dst[i].data) h = k8v4::detail::to_half(*x++);
}

float dot(const float* q, const Block* key, std::size_t n) noexcept {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i)
        for (auto h : key[i].data) sum += *q++ * k8v4::detail::from_half(h);
    return sum;
}

void accum(const Block* values, float weight, float* out, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i)
        for (auto h : values[i].data) *out++ += weight * k8v4::detail::from_half(h);
}

#ifdef K8V4_AVX2
bool has_f16c() noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, 1, 0);
    return (regs[2] & (1 << 29)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 29));
#endif
}
#endif

}  // namespace

const Ops scalar{"Scalar", pack, dot, accum, k8v4::detail::decode<dot, accum>};

const Ops& select() noexcept {
#ifdef K8V4_AVX2
    if (k8v4::resolve_backend() == k8v4::Backend::AVX2 && has_f16c()) return f16c;
#endif
    return scalar;
}

}  // namespace fp16

namespace {

using namespace k8v4;
constexpr std::size_t dim = 128, blocks = dim / block_size;
volatile float sink;

template<class Fn>
double median_us(Fn run) {
    using Clock = std::chrono::steady_clock;
    const auto batch = [&](std::size_t reps) {
        const auto start = Clock::now();
        for (std::size_t rep = 0; rep < reps; ++rep) {
            sink = run();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    std::size_t reps = 1;
    while (batch(reps) < 5000.0) reps *= 2;
    std::array<double, 7> samples{};
    for (double& us : samples) us = batch(reps) / static_cast<double>(reps);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run(std::size_t tokens, const fp16::Ops& fp) {
    const auto n = blocks * tokens;
    std::vector<float> keys(tokens * dim), values(keys.size());
    std::array<float, dim> q{}, out{};
    std::vector<BlockK8> k(n);
    std::vector<BlockV4> v(n);
    std::vector<fp16::Block> kh(n), vh(n);
    std::mt19937 rng(42);
    const auto sample = [&] { return static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f; };
    std::generate(q.begin(), q.end(), sample);
    std::generate(keys.begin(), keys.end(), sample);
    std::generate(values.begin(), values.end(), sample);

    // Each timed pass streams one complete cache. Only cache bytes are counted.
    const auto compare = [&](const char* op, std::size_t packed_size, std::size_t half_size,
                             auto hybrid, auto baseline) {
        const double h = median_us(hybrid);
        const double f = median_us(baseline);
        const auto gbps = [n](std::size_t size, double us) {
            return static_cast<double>(n * size) / (1000.0 * us);
        };
        std::printf("%6zu  %-11s %10.2f %9.2f   %10.2f %9.2f    %5.2fx\n",
                    tokens, op, h, gbps(packed_size, h), f, gbps(half_size, f), f / h);
    };
    constexpr auto hs = sizeof(fp16::Block);
    compare("pack_k8", sizeof(BlockK8), hs, [&] {
        pack_k8(keys, k);
        return static_cast<float>(k.back().scale);
    }, [&] {
        fp.pack(keys.data(), kh.data(), n);
        return static_cast<float>(kh.back().data[0]);
    });
    compare("pack_v4", sizeof(BlockV4), hs, [&] {
        pack_v4(values, v);
        return static_cast<float>(v.back().scale);
    }, [&] {
        fp.pack(values.data(), vh.data(), n);
        return static_cast<float>(vh.back().data[0]);
    });
    compare("dot_q_k8", sizeof(BlockK8), hs, [&] {
        float sum = 0;
        for (std::size_t i = 0; i < n; i += blocks)
            sum += dot_q_k8(q, {k.data() + i, blocks});
        return sum;
    }, [&] {
        float sum = 0;
        for (std::size_t i = 0; i < n; i += blocks)
            sum += fp.dot(q.data(), kh.data() + i, blocks);
        return sum;
    });
    const float weight = 1.0f / static_cast<float>(tokens);
    compare("accum_v4", sizeof(BlockV4), hs, [&] {
        out.fill(0);
        for (std::size_t i = 0; i < n; i += blocks)
            accum_v4({v.data() + i, blocks}, weight, out);
        return out[0];
    }, [&] {
        out.fill(0);
        for (std::size_t i = 0; i < n; i += blocks)
            fp.accum(vh.data() + i, weight, out.data(), blocks);
        return out[0];
    });
    compare("decode", sizeof(BlockK8) + sizeof(BlockV4), 2 * hs, [&] {
        attention_decode_k8v4(q, k, v, out);
        return out[0];
    }, [&] {
        fp.decode(q.data(), kh.data(), vh.data(), out.data(), blocks, tokens);
        return out[0];
    });
    // Verify the baseline used for timing against software binary16.
    std::array<float, dim> expected{};
    fp16::scalar.pack(keys.data(), kh.data(), n);
    fp16::scalar.pack(values.data(), vh.data(), n);
    fp16::scalar.decode(q.data(), kh.data(), vh.data(), expected.data(), blocks, tokens);
    for (std::size_t i = 0; i < dim; ++i) {
        if (!(std::abs(expected[i] - out[i]) < 1e-5f)) {
            std::fprintf(stderr, "FP16 baseline mismatch at dimension %zu\n", i);
            std::exit(1);
        }
    }
}

}  // namespace

int main() {
    const auto& fp = fp16::select();
    std::printf("D=%zu, K8V4=%s, FP16=%s. Median us/pass and cache GB/s.\n", dim,
                resolve_backend() == Backend::AVX2 ? "AVX2/FMA" : "Scalar", fp.name);
    std::puts("   seq  operation      K8V4 us      GB/s      FP16 us      GB/s    FP16/K8V4 time");
    for (const auto tokens : {1024u, 8192u, 32768u}) run(tokens, fp);
}
