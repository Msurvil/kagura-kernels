// SPDX-License-Identifier: MIT
#include <mxfp4/q8_cache.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {

using namespace mxfp4;
using Clock = std::chrono::steady_clock;
constexpr std::size_t width = 4096;
constexpr std::size_t samples = 11;

struct Shape {
    std::size_t tokens, experts, rows;
};

[[noreturn]] void fail(const char* reason) {
    std::fprintf(stderr, "%s\n", reason);
    std::exit(1);
}

struct Trial {
    Shape shape;
    Backend backend;
    std::vector<float> input;
    std::vector<BlockMXFP4> weights;
    std::vector<BlockQ8_32> storage;
    std::vector<float> baseline, reused;

    Trial(Shape s, Backend b)
        : shape(s), backend(b), input(s.tokens * width),
          weights(s.experts * s.rows * (width / block_size)),
          storage(required_blocks(s.tokens, width)),
          baseline(s.experts * s.tokens * s.rows), reused(baseline.size()) {
        std::mt19937 rng(12345);
        for (auto& v : input)
            v = static_cast<float>(static_cast<int>(rng() % 10001) - 5000) / 1000.0f;
        for (auto& w : weights) {
            w.e8m0 = static_cast<std::uint8_t>(121 + rng() % 9);
            for (auto& byte : w.qs) byte = static_cast<std::uint8_t>(rng());
        }
    }

    template<bool Reuse>
    std::size_t run() {
        const auto [tokens, experts, rows] = shape;
        const auto w_stride = rows * (width / block_size);
        const auto y_stride = tokens * rows;
        auto result = std::span(Reuse ? reused : baseline);
        std::size_t encoded = 0;
        Q8Cache cache;
        for (std::size_t e = 0; e < experts; ++e) {
            if (!Reuse || e == 0) {
                cache = quantize_once(input, tokens, width, storage, backend);
                encoded += cache.blocks().size();
            }
            const auto w = std::span(weights).subspan(e * w_stride, w_stride);
            const auto y = result.subspan(e * y_stride, y_stride);
            if (!cache.apply_expert(w, rows, y)) fail("Invalid expert call");
        }
        return encoded;
    }

    void check() const {
        if (std::memcmp(reused.data(), baseline.data(), baseline.size() * sizeof(float)))
            fail("Per-expert and shared outputs differ");
    }

    template<bool Reuse>
    double time_us(std::size_t repeats) {
        std::size_t count = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) count += run<Reuse>();
        const auto end = Clock::now();
        if (count != repeats * storage.size() * (Reuse ? 1 : shape.experts))
            fail("Unexpected quantized block count");
        return std::chrono::duration<double, std::micro>(end - start).count();
    }
};

void measure(Shape shape, Backend backend) {
    Trial trial(shape, backend);
    const auto old_blocks = trial.run<false>();
    const auto new_blocks = trial.run<true>();
    trial.check();

    std::size_t repeats = 1;
    while (trial.time_us<true>(repeats) < 8000.0) repeats *= 2;
    std::array<double, samples> per_expert{}, shared{};
    for (std::size_t i = 0; i < samples; ++i) {
        if (i % 2 == 0) {
            per_expert[i] = trial.time_us<false>(repeats);
            shared[i] = trial.time_us<true>(repeats);
        } else {
            shared[i] = trial.time_us<true>(repeats);
            per_expert[i] = trial.time_us<false>(repeats);
        }
        trial.check();
    }
    std::sort(per_expert.begin(), per_expert.end());
    std::sort(shared.begin(), shared.end());
    const double before = per_expert[samples / 2] / static_cast<double>(repeats);
    const double after = shared[samples / 2] / static_cast<double>(repeats);
    std::printf("%2zu %2zu %4zu    %5zu -> %4zu     %10.2f  %10.2f  %6.2fx\n",
                shape.tokens, shape.experts, shape.rows, old_blocks, new_blocks,
                before, after, before / after);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace mxfp4;
    Backend backend = best_backend();
    if (argc == 2) {
        const std::string_view request = argv[1];
        if (request == "scalar") backend = Backend::scalar;
        else if (request == "avx2") backend = Backend::avx2;
        else if (request == "avx-vnni") backend = Backend::avx_vnni;
        else fail("Expected scalar, avx2 or avx-vnni");
    }
    if (argc > 2 || !available(backend)) fail("Invalid arguments or unsupported backend");
    const char* name = backend == Backend::scalar ? "scalar" :
                       backend == Backend::avx2 ? "avx2" : "avx-vnni";
    std::printf("backend=%s K=%zu median of %zu samples, microseconds per batch\n",
                name, width, samples);
    std::puts(" M  E rows     Q8 blocks       per-expert       reuse  speedup");
    for (std::size_t m : {1, 4, 8}) {
        if (m == 4) {
            measure({m, 1, 16}, backend);
            measure({m, 4, 16}, backend);
        }
        for (std::size_t rows : {1, 16, 128}) measure({m, 8, rows}, backend);
    }
}
