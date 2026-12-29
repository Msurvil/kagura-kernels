// SPDX-License-Identifier: MIT
#include "kv_int4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace kv_int4;
constexpr std::size_t dim = 128;
constexpr std::size_t groups = dim / group_size;
volatile float sink = 0;

template<class Sweep>
double ns_per_token(std::size_t tokens, Sweep sweep) {
    using Clock = std::chrono::steady_clock;
    const auto run = [&](std::size_t repeats) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) sink = sweep();
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    };
    sink = sweep();  // Warm the buffers and dispatch path.
    std::size_t repeats = 1;
    while (run(repeats) < 5e6) repeats *= 2;
    std::array<double, 7> samples{};
    for (double& sample : samples) sample = run(repeats);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2] / static_cast<double>(repeats * tokens);
}

template<class Block, class Pack, class Unpack, class Dot>
void benchmark(const char* format, Backend backend, std::size_t tokens,
               Pack pack, Unpack unpack, Dot dot) {
    std::vector<float> src(tokens * dim), decoded(tokens * dim), weights(tokens);
    std::vector<Block> cache(tokens * groups);
    std::array<float, dim> query{}, out{};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float& x : src) x = random(rng);
    for (float& x : query) x = random(rng);
    for (float& x : weights) x = (random(rng) + 1.0f) / static_cast<float>(tokens);

    constexpr auto bytes = sizeof(Block) * groups;
    const auto report = [&](const char* op, std::size_t streamed, auto sweep) {
        const double ns = ns_per_token(tokens, sweep);
        if (!std::isfinite(sink) || !(ns > 0.0)) std::exit(EXIT_FAILURE);
        std::printf("%-7s %-5s %6zu  %-8s %10.2f %10.2f\n",
                    backend == Backend::Scalar ? "Scalar" : "AVX2", format, tokens,
                    op, ns, static_cast<double>(streamed) / ns);
    };

    report("pack", bytes + dim * sizeof(float), [&] {
        for (std::size_t t = 0; t < tokens; ++t)
            pack(src.data() + t * dim, cache.data() + t * groups, dim, backend);
        return static_cast<float>(cache.back().qs[15]);
    });
    report("unpack", bytes + dim * sizeof(float), [&] {
        for (std::size_t t = 0; t < tokens; ++t)
            unpack(cache.data() + t * groups, decoded.data() + t * dim, dim, backend);
        return decoded.back();
    });
    report("K-dot", bytes, [&] {
        float sum = 0;
        for (std::size_t t = 0; t < tokens; ++t)
            sum += dot(query.data(), cache.data() + t * groups, dim, backend);
        return sum;
    });
    report("V-accum", bytes, [&] {
        out.fill(0);
        for (std::size_t t = 0; t < tokens; ++t)
            weighted_accum_kv_q4(out.data(), weights[t], cache.data() + t * groups, dim, backend);
        return out.back();
    });
}
}  // namespace

int main() {
    using namespace kv_int4;
    std::puts("D=128, single thread, median of 7 batches (one call per token)");
    std::puts("GB/s counts packed KV plus FP32 for pack/unpack, packed KV only for fused ops.");
    std::puts("backend type  tokens  op         ns/token       GB/s");
    for (Backend backend : {Backend::Scalar, Backend::AVX2}) {
        if (resolve_backend(backend) != backend) continue;
        for (std::size_t tokens : {1024u, 8192u, 32768u}) {
            benchmark<BlockKVQ4Asym>("asym", backend, tokens, pack_fp32_to_kv_q4_asym,
                                      unpack_kv_q4_asym_to_fp32, dot_fp32_kv_q4_asym);
            benchmark<BlockKVQ4Sym>("sym", backend, tokens, pack_fp32_to_kv_q4_sym,
                                     unpack_kv_q4_sym_to_fp32, dot_fp32_kv_q4_sym);
        }
    }
}
