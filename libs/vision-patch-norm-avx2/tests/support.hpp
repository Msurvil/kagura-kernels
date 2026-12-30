#pragma once

#include "vision_patch_norm/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <vector>

namespace vpn = vision_patch_norm;

namespace test {

inline void require(bool condition, const char* message,
                    std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "%s(%u) %s\n", where.file_name(),
                     static_cast<unsigned>(where.line()), message);
        std::exit(EXIT_FAILURE);
    }
}

struct Picture {
    int width;
    int height;
    std::size_t stride;
    std::vector<std::uint8_t> bytes;

    Picture(int w, int h, int padding = 0, std::uint32_t seed = 17)
        : width(w), height(h), stride(3 * w + padding), bytes(stride * h - padding) {
        for (auto& value : bytes) {
            seed = seed * 1664525U + 1013904223U;
            value = static_cast<std::uint8_t>(seed >> 24);
        }
    }

    vpn::Image view() const { return {bytes, width, height, stride}; }
    vpn::Roi full() const { return {0, 0, width, height}; }
};

inline vpn::Backend fast() {
    return vpn::avx2_available() ? vpn::Backend::avx2 : vpn::Backend::automatic;
}

inline vpn::Options options(int width, int height, int patch, vpn::Filter filter) {
    return {width, height, patch, filter, {0.481f, 0.458f, 0.408f}, {0.269f, 0.261f, 0.276f}};
}

template <class T>
std::vector<T> run(vpn::Image image, std::span<const vpn::Roi> tiles, const vpn::Options& opt,
                   vpn::Backend backend = vpn::Backend::automatic) {
    const auto sizes = vpn::requirements(image, tiles, opt);
    test::require(sizes.status == vpn::Status::ok, "unexpected invalid dimensions");
    test::require(sizes.elements == tiles.size() * 3 * opt.width * opt.height, "output count");
    std::vector<std::byte> workspace(sizes.workspace_bytes + 1);
    std::vector<T> result(sizes.elements);
    const auto status = vpn::preprocess(image, tiles, opt, std::span<T>{result},
                                        std::span{workspace}.subspan(1), backend);
    test::require(status == vpn::Status::ok, "unexpected preprocessing error");
    return result;
}

inline float parity(vpn::Image image, std::span<const vpn::Roi> tiles, const vpn::Options& opt) {
    const auto gold = test::run<float>(image, tiles, opt, vpn::Backend::scalar);
    const auto result = test::run<float>(image, tiles, opt, test::fast());
    const auto bf16 = test::run<vpn::BFloat16>(image, tiles, opt, test::fast());
    float worst = 0;
    for (std::size_t i = 0; i < gold.size(); ++i) {
        const auto delta = std::abs(gold[i] - result[i]);
        test::require(delta <= 1e-5f, "FP32 scalar and SIMD disagree");
        test::require(bf16[i] == vpn::to_bfloat16(gold[i]), "BF16 scalar and SIMD disagree");
        worst = std::max(worst, delta);
    }
    return worst;
}

} // namespace test
