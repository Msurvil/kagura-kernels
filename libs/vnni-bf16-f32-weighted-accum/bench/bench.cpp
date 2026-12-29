#include <vnni/weighted_accum.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

using namespace vnni;
using Word = std::uint16_t;
using Clock = std::chrono::steady_clock;

void check(Status status) {
    if (status != Status::ok) {
        std::fprintf(stderr, "Kernel returned error %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

std::vector<float> inputs(std::size_t count) {
    std::vector<float> x(count);
    std::uint32_t state = 0x10832e17u;
    for (auto& v : x) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
    return x;
}

template<class T, class Run>
double measure(std::size_t bytes, std::vector<T>& dst, Run run) {
    auto sample = [&](std::size_t iterations) {
        std::fill(dst.begin(), dst.end(), T{});
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            check(run());
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto end = Clock::now();
        return std::chrono::duration<double>(end - start).count();
    };
    // Warm the data and batch enough calls to amortize the clock reads.
    std::size_t calls = 1;
    while (sample(calls) < 0.004) calls *= 2;
    std::array<double, 9> timings{};
    for (auto& t : timings) t = sample(calls);
    std::sort(timings.begin(), timings.end());
    return static_cast<double>(bytes) * static_cast<double>(calls) * 1e-9 / timings[4];
}

template<class T, class Run>
void report(const char* name, Shape shape, std::size_t bytes, std::vector<T>& dst, Run run) {
    std::fill(dst.begin(), dst.end(), T{});
    check(run(Backend::scalar));
    const auto expected = dst;
    std::printf("%-18s %2zu %2zu", name, shape.rows, shape.top_k);
    for (Backend b : {Backend::scalar, Backend::avx2, Backend::avx_vnni}) {
        if (b == Backend::avx_vnni && !available(b)) continue;
        if (!available(b)) {
            std::printf("%12s", "n/a");
            continue;
        }
        std::fill(dst.begin(), dst.end(), T{});
        check(run(b));
        if (std::memcmp(dst.data(), expected.data(), dst.size() * sizeof(T)) != 0) {
            std::fprintf(stderr, "Backend mismatch for %s\n", name);
            std::exit(1);
        }
        const auto gbps = measure(bytes, dst, [&] { return run(b); });
        std::printf("%12.2f", gbps);
    }
    std::printf("\n");
}

void conversions(std::size_t rows) {
    const auto count = rows * hidden_size;
    const auto src = inputs(count);
    std::vector<Word> bits(count);
    std::vector<float> dst(count);
    const auto bytes = count * (sizeof(Word) + sizeof(float));
    report("FP32 -> BF16", {rows, 0}, bytes, bits,
           [&](Backend b) { return f32_to_bf16(src, bits, b); });
    report("BF16 -> FP32", {rows, 0}, bytes, dst,
           [&](Backend b) { return bf16_to_f32(bits, dst, b); });
    report("FP32 -> FP16", {rows, 0}, bytes, bits,
           [&](Backend b) { return f32_to_fp16(src, bits, b); });
    report("FP16 -> FP32", {rows, 0}, bytes, dst,
           [&](Backend b) { return fp16_to_f32(bits, dst, b); });
}

void accumulation(Shape shape) {
    const auto weights = inputs(shape.rows * shape.top_k);
    const auto src = inputs(weights.size() * hidden_size);
    std::vector<Word> bits(src.size());
    std::vector<float> dst(shape.rows * hidden_size);
    const auto common = (weights.size() + 2 * dst.size()) * sizeof(float);
    check(f32_to_bf16(src, bits));
    report("BF16 accumulate", shape, common + bits.size() * sizeof(Word), dst,
           [&](Backend b) { return accumulate_bf16(shape, bits, weights, dst, b); });
    check(f32_to_fp16(src, bits));
    report("FP16 accumulate", shape, common + bits.size() * sizeof(Word), dst,
           [&](Backend b) { return accumulate_fp16(shape, bits, weights, dst, b); });
    report("FP32 accumulate", shape, common + src.size() * sizeof(float), dst,
           [&](Backend b) { return accumulate_f32(shape, src, weights, dst, b); });
}

} // namespace

int main(int argc, char** argv) {
    const bool all = argc == 2 && std::string_view(argv[1]) == "--all";
    if (argc != 1 && !all) {
        std::fprintf(stderr, "Usage: vnni_bench [--all]\n");
        return 2;
    }
    std::printf("H = %zu, effective GB/s, median of 9 batches\n", hidden_size);
    std::printf("%-18s %2s %2s%12s%12s%s\n", "Operation", "M", "K", "Scalar", "AVX2",
                available(Backend::avx_vnni) ? "    AVX-VNNI" : "");
    if (all) {
        for (std::size_t m = 1; m <= 8; ++m) {
            conversions(m);
            for (std::size_t k = 6; k <= 8; ++k) accumulation({m, k});
        }
    } else {
        conversions(8);
        for (auto shape : {Shape{1, 6}, Shape{4, 7}, Shape{8, 8}}) accumulation(shape);
    }
}
