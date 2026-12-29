// SPDX-License-Identifier: MIT
#pragma once

#include <zhl/entropy.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string_view>

namespace samples {

inline constexpr std::size_t mib = 1u << 20;

inline double entropy(zhl::ByteView bytes) {
    if (bytes.empty()) return 0.0;
    std::array<std::size_t, 256> counts{};
    for (auto s : bytes) ++counts[s];
    double result = 0;
    for (auto count : counts) {
        if (count == 0) continue;
        const double p = static_cast<double>(count) / static_cast<double>(bytes.size());
        result -= p * std::log2(p);
    }
    return result;
}

inline double rate(zhl::ByteView frame, zhl::ByteView input) {
    return 8.0 * static_cast<double>(frame.size()) / static_cast<double>(input.size());
}

inline zhl::Bytes weights(std::size_t n) {
    std::mt19937 random(101);
    std::normal_distribution<double> gaussian(128.0, 9.0);
    zhl::Bytes data(n);
    for (auto& s : data)
        s = static_cast<std::uint8_t>(std::clamp(std::lround(gaussian(random)), 0L, 255L));
    return data;
}

inline zhl::Bytes text(std::size_t n) {
    constexpr std::string_view paragraph =
        "A light rain began just before noon. The crew rolled the brass telescope "
        "back under the roof and waited for the sky to clear. At 8 p.m. the wind "
        "changed direction, the last clouds broke apart, and a thin crescent moon "
        "appeared over the ridge. We counted 17 bright stars in the first minute.\n";
    zhl::Bytes data(n);
    for (std::size_t i = 0; i < n; ++i)
        data[i] = static_cast<std::uint8_t>(paragraph[i % paragraph.size()]);
    return data;
}

inline zhl::Bytes uniform(std::size_t n) {
    std::mt19937 random(102);
    zhl::Bytes data(n);
    for (auto& s : data) s = static_cast<std::uint8_t>(random() >> 24);
    return data;
}

inline zhl::Bytes zipf(std::size_t n) {
    std::array<double, 64> weights{};
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = std::pow(i + 1.0, -1.3);
    std::mt19937 random(103);
    std::discrete_distribution<unsigned> zipf(weights.begin(), weights.end());
    zhl::Bytes data(n);
    for (auto& s : data) s = static_cast<std::uint8_t>(zipf(random));
    return data;
}

inline zhl::Bytes dominant(std::size_t n) {
    std::mt19937 random(104);
    zhl::Bytes data(n);
    for (auto& s : data)
        s = random() % 100 == 0 ? static_cast<std::uint8_t>(1 + random() % 7) : 0;
    return data;
}

} // namespace samples
