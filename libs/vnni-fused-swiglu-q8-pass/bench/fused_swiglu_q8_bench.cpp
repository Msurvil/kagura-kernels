#include <swiglu_q8/swiglu_q8.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {
namespace sq = swiglu_q8;

constexpr int rounds = 9;
constexpr std::size_t target_values = 524288;
constexpr std::size_t stream_values = 8 * 1024 * 1024;

void measure(std::size_t rows, std::size_t width, sq::Precision mode, bool stream) {
    const std::size_t count = rows * width;
    const auto target = stream ? stream_values : target_values;
    const auto iterations = (target + count - 1) / count;
    const auto size = stream ? iterations * count : count;
    std::vector<float> gate(size), up(size), scratch(size);
    std::mt19937 random(20260405);
    for (std::size_t i = 0; i < size; ++i) {
        gate[i] = static_cast<float>(random() >> 8) * 0x1p-20f - 8;
        up[i] = static_cast<float>(random() >> 8) * 0x1p-21f - 4;
    }
    std::vector<sq::Block> blocks(size / sq::block_size);
    const auto run = [&](int method, std::size_t base) {
        const sq::Batch batch{rows, width, std::span(gate).subspan(base, count),
                              std::span(up).subspan(base, count)};
        const auto out = std::span(blocks).subspan(base / sq::block_size, count / sq::block_size);
        bool ok;
        switch (method) {
        case 0: ok = sq::fused(batch, out, mode); break;
        case 1: ok = sq::unfused(batch, out, std::span(scratch).subspan(base, count), mode); break;
        default: ok = sq::reference(batch, out, mode); break;
        }
        if (!ok) {
            std::abort();
        }
        std::atomic_signal_fence(std::memory_order_seq_cst);
    };

    run(0, 0);
    const auto out = std::span(blocks).first(count / sq::block_size);
    const std::vector<sq::Block> expected(out.begin(), out.end());
    run(1, 0);
    if (std::memcmp(out.data(), expected.data(), out.size() * sizeof(sq::Block)) != 0) {
        std::fprintf(stderr, "AVX2 results disagree\n");
        std::exit(1);
    }
    run(2, 0);
    for (std::size_t i = 0; i < out.size(); ++i) {
        for (int h = 0; h < 2; ++h) {
            if (out[i].bsums[h] != expected[i].bsums[h]) {
                std::fprintf(stderr, "Scalar half-block sum mismatch\n");
                std::exit(1);
            }
        }
    }

    using Clock = std::chrono::steady_clock;
    std::array<std::array<double, rounds>, 3> samples{};
    for (int r = 0; r < rounds; ++r) {
        for (int offset = 0; offset < 3; ++offset) {
            const int method = (r + offset) % 3;
            const auto start = Clock::now();
            for (std::size_t i = 0; i < iterations; ++i) {
                run(method, stream ? i * count : 0);
            }
            const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
            samples[method][r] = elapsed.count() / static_cast<double>(iterations * rows);
        }
    }

    const auto bytes = width * 2 * sizeof(float) + (width / sq::block_size) * sizeof(sq::Block);
    std::printf("%4s %4zu %zu", mode == sq::Precision::bf16 ? "BF16" : "FP32", width, rows);
    for (auto& sample : samples) {
        std::sort(sample.begin(), sample.end());
        const double us = sample[rounds / 2];
        std::printf("   %7.3f %6.2f", us, static_cast<double>(bytes) / (1000.0 * us));
    }
    const double fused_us = samples[0][rounds / 2];
    std::printf("    %5.3fx   %5.3fx\n", samples[1][rounds / 2] / fused_us,
                samples[2][rounds / 2] / fused_us);
}
} // namespace

int main(int argc, char** argv) {
    const bool stream = argc == 2 && std::string_view(argv[1]) == "--stream";
    if (argc > 1 && !stream) {
        std::fprintf(stderr, "Usage: fused_swiglu_q8_bench [--stream]\n");
        return 1;
    }
    std::puts(stream ? "Streaming over at least 64 MiB of inputs" : "Reusing one batch");
    std::puts("Median us/token and effective GB/s, speedup = other time / fused time");
    std::puts("                        Fused          Unfused           Scalar       Speedups");
    std::puts("Mode    I M        us   GB/s        us   GB/s        us   GB/s      U/F      S/F");
    for (auto mode : {sq::Precision::fp32, sq::Precision::bf16}) {
        for (std::size_t width : {2304, 4096, 8192}) {
            for (std::size_t rows : {1, 4, 5, 8}) {
                measure(rows, width, mode, stream);
            }
        }
    }
}
