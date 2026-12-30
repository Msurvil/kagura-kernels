#include "vision_patch_norm/preprocess.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace vpn = vision_patch_norm;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int repeats = 7;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

template <class T>
void benchmark(vpn::Image image, std::span<const vpn::Roi> tiles, vpn::Filter filter) {
    const vpn::Options options{448, 448, 14, filter, {0.481f, 0.458f, 0.408f},
                               {0.269f, 0.261f, 0.276f}};
    const auto sizes = vpn::requirements(image, tiles, options);
    ::check(sizes.status == vpn::Status::ok, "Invalid benchmark dimensions");
    std::vector<std::byte> workspace(sizes.workspace_bytes);
    std::vector<T> reference(sizes.elements);
    std::vector<T> actual(sizes.elements);
    const auto measure = [&](vpn::Backend backend, std::span<T> dest) {
        const auto start = Clock::now();
        const auto status = vpn::preprocess(image, tiles, options, dest, workspace, backend);
        const auto elapsed = Clock::now() - start;
        ::check(status == vpn::Status::ok, "Benchmark call failed");
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };

    measure(vpn::Backend::scalar, reference);
    measure(vpn::Backend::avx2, actual);
    ::check(actual == reference, "SIMD output differs from scalar during warm-up");

    std::array<double, repeats> scalar{};
    std::array<double, repeats> avx2{};
    for (int i = 0; i < repeats; ++i) {
        if (i % 2 == 0) {
            scalar[i] = measure(vpn::Backend::scalar, reference);
            avx2[i] = measure(vpn::Backend::avx2, actual);
        } else {
            avx2[i] = measure(vpn::Backend::avx2, actual);
            scalar[i] = measure(vpn::Backend::scalar, reference);
        }
    }
    ::check(actual == reference, "SIMD output differs from scalar after measurement");
    std::sort(scalar.begin(), scalar.end());
    std::sort(avx2.begin(), avx2.end());
    const double baseline = scalar[repeats / 2];
    const double simd = avx2[repeats / 2];
    const double kpixels = static_cast<double>(image.width) * image.height / 1000.0;
    std::printf("%dx%d  %-8s  %s  %9.3f  %9.1f  %9.3f  %9.1f  %6.2fx\n",
                image.width, image.height,
                filter == vpn::Filter::bilinear ? "bilinear" : "bicubic",
                std::is_same_v<T, float> ? "FP32" : "BF16",
                baseline, kpixels / baseline, simd, kpixels / simd, baseline / simd);
}

void run_image(int width, int height) {
    const auto stride = static_cast<std::size_t>(3 * width);
    std::vector<std::uint8_t> bytes(stride * height);
    std::uint32_t state = 17;
    for (auto& value : bytes) {
        state = state * 1664525U + 1013904223U;
        value = static_cast<std::uint8_t>(state >> 24);
    }
    const vpn::Image image{bytes, width, height, stride};
    std::array<vpn::Roi, 6> tiles{};
    const int w = width / 3;
    const int h = height / 2;
    for (int index = 0; index < 6; ++index) {
        tiles[index] = {index % 3 * w, index / 3 * h, w, h};
    }
    for (auto filter : {vpn::Filter::bilinear, vpn::Filter::bicubic}) {
        ::benchmark<float>(image, tiles, filter);
        ::benchmark<vpn::BFloat16>(image, tiles, filter);
    }
}

} // namespace

int main() {
    ::check(vpn::avx2_available(), "This comparison requires AVX2 and FMA support");
    std::printf("3x2 tiles -> 6 x 448x448, patch 14, median of %d calls per backend\n", repeats);
    std::puts("Latency in ms/image, throughput in input Mpixels/s");
    std::puts("Input      Filter    Type  Scalar ms       MP/s    AVX2 ms       MP/s  Speedup");
    ::run_image(1920, 1080);
    ::run_image(3840, 2160);
    return 0;
}
