// SPDX-License-Identifier: MIT
#include "avx_q6k_lmhead.hpp"
#include "topk.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace q6k;
using Clock = std::chrono::steady_clock;
constexpr std::size_t k = 8, repeats = 11;
using Samples = std::array<double, repeats>;

const char* backend_name() {
    switch (best_backend()) {
    case Backend::AVX_VNNI: return "AVX-VNNI";
    case Backend::AVX2: return "AVX2";
    default: return "Scalar";
    }
}

void require(bool ok) {
    if (!ok) {
        std::fputs("Benchmark call or result comparison failed\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(Samples times) {
    std::sort(times.begin(), times.end());
    return times[repeats / 2];
}

void measure(LmHeadView view, std::size_t m, std::span<const float> x) {
    const auto vocab = view.vocab_size;
    std::vector<BlockQ8K> scratch(m * view.hidden_dim / QK_K);
    std::vector<float> logits(m * vocab);
    std::vector<TopKEntry> reference(m * k), top(m * k);
    Samples gemv{}, full{}, stream{};
    auto materialize = [&](std::size_t i) {
        const auto start = Clock::now();
        require(lmhead_gemv_q6k(view, m, x, scratch, logits));
        gemv[i] = elapsed(start);
        for (std::size_t t = 0; t < m; ++t) {
            auto heap = std::span{reference}.subspan(t * k, k);
            detail::select_chunk(heap, std::span{logits}.subspan(t * vocab, vocab), 0);
            detail::finish_topk(heap);
        }
        full[i] = elapsed(start);
    };
    auto streaming = [&](std::size_t i) {
        const auto start = Clock::now();
        require(lmhead_topk_q6k(view, m, x, scratch, top, k));
        stream[i] = elapsed(start);
    };
    // Warm both paths. Alternate their order to reduce timing bias.
    materialize(0);
    streaming(0);
    for (std::size_t i = 0; i < repeats; ++i) {
        if (i % 2 == 0) {
            materialize(i);
            streaming(i);
        } else {
            streaming(i);
            materialize(i);
        }
        for (std::size_t j = 0; j < top.size(); ++j) {
            require(reference[j].token_id == top[j].token_id &&
                    std::bit_cast<std::uint32_t>(reference[j].logit) ==
                    std::bit_cast<std::uint32_t>(top[j].logit));
        }
    }
    const double bytes = static_cast<double>(view.weights.size());
    const double a = median(gemv), b = median(full), c = median(stream);
    std::printf("%7zu %5zu %2zu  %9.3f %8.2f  %9.3f %8.2f  %9.3f %8.2f  %7.3fx\n",
                vocab, view.hidden_dim, m, a, bytes / (a * 1e6), b, bytes / (b * 1e6),
                c, bytes / (c * 1e6), b / c);
    std::fflush(stdout);
}

void run(std::size_t vocab, std::size_t h) {
    std::mt19937 rng(2026);
    std::vector<BlockQ6K> weights(vocab * (h / QK_K));
    // Every pattern of packed weight bits is valid. Vary all planes,
    // signed subscales and finite normal binary16 scales outside timing.
    for (auto& w : weights) {
        for (auto& b : w.ql) b = static_cast<std::uint8_t>(rng());
        for (auto& b : w.qh) b = static_cast<std::uint8_t>(rng());
        for (auto& s : w.scales) s = static_cast<std::int8_t>(rng());
        w.d = static_cast<std::uint16_t>(0x0800 + rng() % 1024);
    }
    std::vector<float> x(max_m * h);
    for (float& value : x) value = static_cast<float>(static_cast<int>(rng() % 65537) - 32768) / 8192;
    LmHeadView view{std::as_bytes(std::span{weights}), vocab, h, h / QK_K * sizeof(BlockQ6K)};
    for (std::size_t m : {1u, 4u, 8u}) measure(view, m, x);
}

}  // namespace

int main() {
    std::printf("%s | K=%zu | median of %zu | effective GB/s = packed weights / wall time\n",
                backend_name(), k, repeats);
    std::puts("Full includes selection after GEMV. Stream selects within each 64-row tile.");
    std::puts("  vocab     H  M    GEMV ms     GB/s    full ms     GB/s  stream ms     GB/s  full/stream");
    run(32768, 2048);
    run(131072, 4096);
}
