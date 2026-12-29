#include "iq/micro.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string_view>
#include <vector>

namespace {
using namespace iq;
using Clock = std::chrono::steady_clock;
constexpr unsigned samples = 5;

void require(bool ok, const char* error) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", error);
        std::exit(EXIT_FAILURE);
    }
}

struct Random {
    std::uint32_t state = 2026;
    std::uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
};

template<class Block>
void fill(std::vector<Block>& blocks, Random& rng) {
    for (auto& b : blocks) {
        auto* bytes = reinterpret_cast<unsigned char*>(&b);
        for (std::size_t i = 2; i < sizeof(b); ++i) {
            bytes[i] = static_cast<unsigned char>(rng.next() >> 24);
        }
        b.d = 0x0c00; // 2^-12
    }
}

template<class T>
void flush(const std::vector<T>& v) {
    const auto bytes = std::as_bytes(std::span{v});
    for (std::size_t i = 0; i < bytes.size(); i += 64) {
        _mm_clflush(bytes.data() + i);
    }
    // A non-aligned buffer may straddle one additional cache line.
    _mm_clflush(&bytes.back());
}

double median(std::array<double, samples> times) {
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

template<class Block>
void measure(const char* format, std::size_t h, std::size_t i, Backend backend) {
    const auto blocks = h * i / QK_K;
    const double bytes = double(3 * blocks * sizeof(Block));
    std::vector<Block> gate(blocks), up(blocks), down(blocks);
    Random rng;
    fill(gate, rng);
    fill(up, rng);
    fill(down, rng);
    const HeterogeneousExpertView weights{
        {std::span<const Block>{gate}, i, h}, {std::span<const Block>{up}, i, h},
        {std::span<const Block>{down}, h, i}
    };
    for (unsigned m : {1u, 4u, 5u, 8u}) {
        std::vector<float> activations(m * h), a(m * i), b(m * i);
        std::vector<BlockQ8K> input(m * h / QK_K), hidden(m * i / QK_K);
        std::vector<float> one(m * h), two(m * h);
        for (auto& x : activations) {
            x = float(int(rng.next() >> 16) - 32768) / 32768.0f;
        }
        require(quantize_q8_k(activations, input) == Status::Ok, "quantization failed");
        const ExpertWorkspace workspace{a, b, hidden};
        const auto run = [&](RowMode mode) {
            auto& y = mode == RowMode::One ? one : two;
            const auto start = Clock::now();
            const auto status = expert(weights, input, y, workspace, m, backend, mode);
            const auto stop = Clock::now();
            require(status == Status::Ok, "expert failed");
            return std::chrono::duration<double, std::milli>(stop - start).count();
        };
        // Resolve dispatch, touch scratch/output pages, and verify both kernels.
        run(RowMode::One);
        run(RowMode::Two);
        require(std::memcmp(one.data(), two.data(), one.size() * sizeof(float)) == 0,
                "row modes disagree");
        require(std::all_of(one.begin(), one.end(), [](float v) { return std::isfinite(v); }),
                "non-finite output");
        std::array<double, samples> times[2]{};
        for (unsigned n = 0; n < samples; ++n) {
            for (unsigned pass = 0; pass < 2; ++pass) {
                const unsigned mode = (pass + n) % 2;
                flush(gate);
                flush(up);
                flush(down);
                flush(input);
                _mm_mfence();
                times[mode][n] = run(mode ? RowMode::Two : RowMode::One);
            }
        }
        const auto t1 = median(times[0]), t2 = median(times[1]);
        std::printf("%-9s %4zu %4zu %u  %9.3f %8.3f  %9.3f %8.3f  %6.2fx\n",
                    format, h, i, m, t1, bytes / (1e6 * t1), t2, bytes / (1e6 * t2), t1 / t2);
        std::fflush(stdout);
    }
}

const char* label(Backend backend) {
    switch (backend) {
        case Backend::Scalar: return "scalar";
        case Backend::AVX2: return "avx2";
        case Backend::AVX_VNNI: return "vnni";
        default: return "auto";
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view arg = argc == 2 ? argv[1] : "auto";
    Backend backend = Backend::Auto;
    for (auto b : {Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI}) {
        if (arg == label(b)) {
            backend = b;
        }
    }
    require(argc <= 2 && arg == label(backend), "Usage: bench_iq_vnni_micro [auto|scalar|avx2|vnni]");
    if (backend == Backend::Auto) {
        backend = best_backend();
    }
    require(available(backend), "Requested backend unavailable");
    std::printf("Cold DRAM, %s, median of %u, ms/expert and compressed weight GB/s\n",
                label(backend), samples);
    std::puts("format       H    I M    1row_ms     GB/s    2row_ms     GB/s  speedup");
    for (const auto h : {2048u, 5120u}) {
        const auto i = h == 2048 ? 1024u : 2304u;
        measure<BlockIQ2XS>("IQ2_XS", h, i, backend);
        measure<BlockIQ2S>("IQ2_S", h, i, backend);
        measure<BlockIQ3XXS>("IQ3_XXS", h, i, backend);
    }
}
