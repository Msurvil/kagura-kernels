// SPDX-License-Identifier: MIT
#include "tensor_transpose_simd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
namespace tts = tensor_transpose_simd;
using tts::Backend;
using std::size_t;

template <class Run>
double bandwidth(size_t bytes, Run run) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t target = 128 * 1024 * 1024;
    if (bytes == 0) return 0.0;
    const size_t repeat = 1 + (target - 1) / bytes;
    std::array<double, 7> samples{};
    run(); // Touch all pages and warm up dispatch outside the measurement.
    for (auto& sample : samples) {
        const auto start = Clock::now();
        for (size_t i = 0; i < repeat; ++i) {
            run();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        sample = static_cast<double>(bytes * repeat) / seconds / 1e9;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <tts::Element T, class Transform>
void report(const char* type, const char* layout, size_t count, Transform transform) {
    std::vector<T> src(count), dst(count);
    for (size_t i = 0; i < count; ++i) src[i] = static_cast<T>((i * 23 + i / 79) % 251);
    const auto measure = [&](Backend backend) {
        return bandwidth(2 * count * sizeof(T), [&] {
            transform(src.data(), dst.data(), backend);
        });
    };
    const double scalar = measure(Backend::Scalar);
    const double automatic = measure(Backend::Auto);
    std::printf("%-6s %-20s %9.2f %9.2f\n", type, layout, scalar, automatic);
}

template <tts::Element T, auto Transpose>
void benchmark(const char* type) {
    struct Matrix { size_t rows, cols; const char* name; };
    constexpr Matrix sizes[]{{1024, 1024, "1024x1024"}, {4096, 4096, "4096x4096"},
                             {4096, 128, "4096x128"}};
    for (const auto& m : sizes) {
        report<T>(type, m.name, m.rows * m.cols, [&](const T* src, T* dst, Backend backend) {
            Transpose(src, dst, m.rows, m.cols, m.cols, m.rows, backend);
        });
    }

    constexpr std::array<size_t, 4> shape{4, 512, 32, 128}, order{0, 2, 1, 3};
    report<T>(type, "BTHD -> BHTD", shape[0] * shape[1] * shape[2] * shape[3],
              [&](const T* src, T* dst, Backend backend) {
                  if (!tts::permute(src, dst, shape, order, backend)) std::abort();
              });
}
} // namespace

int main() {
    std::printf("Auto = %s. Median GB/s, read + write. BTHD = 4x512x32x128.\n",
                tts::resolve_backend() == Backend::AVX2 ? "AVX2" : "Scalar");
    std::printf("%-6s %-20s %9s %9s\n", "Type", "Layout", "Scalar", "Auto");
    benchmark<float, tts::transpose_f32>("FP32");
    benchmark<std::uint16_t, tts::transpose_u16>("FP16");
    benchmark<std::uint8_t, tts::transpose_u8>("INT8");
}
