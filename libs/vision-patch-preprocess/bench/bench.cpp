// SPDX-License-Identifier: MIT
#include "vision_patch/preprocess.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace vision_patch;
constexpr Size source{1920, 1080};
constexpr Size target{448, 448};
constexpr Size patch{14, 14};
constexpr auto pixels = target.width * target.height;
constexpr Normalization norm{{0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f}};

void measure(Image input, Filter filter, Backend backend) {
    std::vector<std::uint8_t> resized(pixels * 3);
    std::vector<ResizeBlock> scratch(resize_scratch_blocks(target.width));
    std::vector<float> tokens(pixels * 3);
    const auto pipeline = [&] {
        if (resize_rgb_u8(input, {resized, target}, filter, scratch, backend) != Status::Ok ||
            rgb_u8_to_patches_f32_norm({resized, target}, tokens, patch, norm, backend) != Status::Ok)
            std::exit(1);
    };
    for (int i = 0; i < 5; ++i) pipeline();

    using clock = std::chrono::steady_clock;
    std::array<double, 51> samples{};
    for (auto& ms : samples) {
        const auto begin = clock::now();
        pipeline();
        const auto end = clock::now();
        ms = std::chrono::duration<double, std::milli>(end - begin).count();
    }
    std::sort(samples.begin(), samples.end());
    const double ms = samples[samples.size() / 2];
    double sum = 0.0;
    for (const auto x : tokens) sum += x;
    std::printf("%-8s  %-8s  %8.3f ms/image  %8.1f input MPixels/s  %7.1f output MPixels/s  checksum %.5f\n",
                backend == Backend::Scalar ? "Scalar" : "AVX2/FMA",
                filter == Filter::Bilinear ? "bilinear" : "bicubic", ms,
                source.width * source.height / (1000.0 * ms), pixels / (1000.0 * ms), sum);
}
}  // namespace

int main() {
    std::vector<std::uint8_t> rgb(source.width * source.height * 3);
    std::uint32_t state = 0;
    for (auto& byte : rgb) {
        state = 1664525u * state + 1013904223u;
        byte = static_cast<std::uint8_t>(state >> 24);
    }
    std::puts("1920x1080 RGB -> 448x448 -> 14x14 normalized FP32 patches, median of 51 images");
    for (auto filter : {Filter::Bilinear, Filter::Bicubic}) {
        measure({rgb, source}, filter, Backend::Scalar);
        if (native_backend() == Backend::AVX2) measure({rgb, source}, filter, Backend::AVX2);
    }
}
