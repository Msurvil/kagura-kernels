#pragma once

#include <mla/pack.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s(%d) failed %s\n", __FILE__, __LINE__, #expr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)

namespace cases {

inline mla::Row sample(std::uint32_t seed) {
    auto next = [&seed](int block) {
        seed = 1664525u * seed + 1013904223u;
        return std::ldexp(static_cast<float>(seed >> 8) - 8388608.0f, -36 + 8 * block);
    };
    mla::Row row{};
    for (int i = 0; i < mla::latent_size; ++i) row.c_kv[i] = next(i / mla::latent_block);
    for (int i = 0; i < mla::rope_size; ++i) row.k_pe[i] = next(i / mla::rope_block);
    return row;
}

inline mla::Row special() {
    using limits = std::numeric_limits<float>;
    constexpr float t = limits::denorm_min();
    constexpr float h = limits::max();
    constexpr float inf = limits::infinity();
    constexpr float nan = limits::quiet_NaN();
    constexpr float values[4][8] = {
        {-0.0f, nan, inf, -inf, 0.0f, -nan, 0.0f, -0.0f},
        {t, -t, 0.0f, -0.0f, t, -t, -t, t},
        {h, -h, 1.0f, -1.0f, h / 2, -h / 4, nan, -inf},
        {0.0f, 1.0f, -2.0f, 3.0f, -0.25f, inf, -inf, nan}
    };
    mla::Row row{};
    for (int block = 0; block < mla::blocks; ++block) {
        for (int i = 0; i < 8; ++i) {
            row.c_kv[block * mla::latent_block + i] = values[block][i];
            row.k_pe[block * mla::rope_block + i] = values[block][i];
        }
    }
    return row;
}

// Exercise arbitrary binary32 exponents, including subnormals and non-finites.
inline mla::Row wide(std::uint32_t seed) {
    auto next = [&seed]() {
        seed = 1664525u * seed + 1013904223u;
        return std::bit_cast<float>(seed);
    };
    mla::Row row{};
    for (float& x : row.c_kv) x = next();
    for (float& x : row.k_pe) x = next();
    return row;
}

inline mla::Row tiny() {
    // Peak/limit can round down to zero, clip the largest code, or cross
    // from a subnormal into a normal scale.
    constexpr float t = std::numeric_limits<float>::denorm_min();
    constexpr float n = std::numeric_limits<float>::min();
    constexpr float c_peaks[] = {224 * t, 670 * t, 447 * n, 449 * n};
    constexpr float k_peaks[] = {3 * t, 8 * t, 5 * n, 7 * n};
    mla::Row row{};
    for (int b = 0; b < mla::blocks; ++b) {
        for (int i = 0; i < mla::latent_block; ++i)
            row.c_kv[b * mla::latent_block + i] = (i % 2 ? -1 : 1) * c_peaks[b] / (i + 1);
        for (int i = 0; i < mla::rope_block; ++i)
            row.k_pe[b * mla::rope_block + i] = (i % 2 ? -1 : 1) * k_peaks[b] / (i + 1);
    }
    return row;
}

inline mla::Row ties() {
    mla::Row row{};
    row.c_kv[0] = 448.0f;
    row.k_pe[0] = 6.0f;
    for (int i = 1; i < mla::latent_block; ++i) row.c_kv[i] = (2 * i - 1) / 1024.0f;
    for (int i = 1; i < mla::rope_block; ++i) row.k_pe[i] = i / 4.0f;
    return row;
}

} // namespace cases
