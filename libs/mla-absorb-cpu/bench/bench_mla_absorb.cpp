// SPDX-License-Identifier: MIT
#include "../support/samples.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

using std::size_t;
using Clock = std::chrono::steady_clock;

template<size_t repetitions>
double measure(auto decode, const mla::Shape& s, const mla::Inputs& in,
               std::span<float> out, std::span<std::byte> scratch) {
    std::array<double, repetitions> times{};
    for (size_t i = 0; i <= repetitions; ++i) {
        const auto start = Clock::now();
        const auto status = decode(s, in, out, scratch, mla::Backend::Auto);
        const auto stop = Clock::now();
        if (status != mla::Status::Success) {
            std::fprintf(stderr, "Decode failed (%d)\n", static_cast<int>(status));
            std::exit(EXIT_FAILURE);
        }
        if (i) times[i - 1] = std::chrono::duration<double, std::micro>(stop - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[repetitions / 2];
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view format = argc == 2 ? argv[1] : "fp32";
    mla::CacheType type = mla::CacheType::FP32;
    if (format == "fp16") type = mla::CacheType::FP16;
    else if (format == "bf16") type = mla::CacheType::BF16;
    else if (format != "fp32" || argc > 2) {
        std::fprintf(stderr, "Usage: bench_mla_absorb [fp32|fp16|bf16]\n");
        return EXIT_FAILURE;
    }

    mla::Shape shape{32, 512, 64, 128, 128, 16384};
    samples::Data data(shape);
    const auto in = data.inputs(type);
    std::vector<std::byte> scratch(mla::mla_scratch_bytes(shape));
    std::vector<float> reference(shape.n_heads * shape.d_v), absorbed(reference.size());
    const size_t width = type == mla::CacheType::FP32 ? 4 : 2;
    const size_t compressed = (shape.d_c + shape.d_rope) * width;
    const size_t expanded = (shape.n_heads * (shape.d_nope + shape.d_v) + shape.d_rope) * width;
    std::printf("%s %s | H=32 C=512 R=64 K=V=128 | scratch=%zu bytes\n",
                mla::avx2_available() ? "AVX2" : "Scalar", format.data(), scratch.size());
    std::printf("Bytes per cached token: %zu compressed, %zu expanded (%.2fx, shared RoPE)\n",
                compressed, expanded, static_cast<double>(expanded) / static_cast<double>(compressed));
    std::puts("Median us/token | GB/s counts unique compressed KV bytes per decode");
    std::puts("seq_len   explicit_us   absorbed_us   speedup   explicit_GB/s   absorbed_GB/s   max_abs_err");
    std::fflush(stdout);
    for (size_t tokens : {512u, 4096u, 16384u}) {
        shape.seq_len = tokens;
        const double slow = measure<3>(mla::mla_decode_explicit, shape, in, reference, scratch);
        const double fast = measure<7>(mla::mla_decode, shape, in, absorbed, scratch);
        const float error = samples::max_error(reference, absorbed);
        const double kb = static_cast<double>(tokens * compressed) / 1000.0;
        std::printf("%7zu %13.1f %13.1f %8.1fx %15.4f %15.3f %13.3g\n",
                    tokens, slow, fast, slow / fast, kb / slow, kb / fast, error);
        std::fflush(stdout);
        if (!(error < 1.0e-4f)) return EXIT_FAILURE;
    }
}
