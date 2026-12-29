#pragma once

#include "grad_ckpt/sweep.hpp"

#include <array>
#include <cstddef>

namespace workload {

inline constexpr auto fixed_bytes = 12 * grad_ckpt::GiB;

template<std::size_t N>
constexpr std::array<grad_ckpt::Layer, N> per_token() {
    std::array<grad_ckpt::Layer, N> layers{};
    for (std::size_t i = 0; i < N; ++i) {
        const bool expert = i % 4 == 3;
        const std::uint64_t forward = 2400 + (i * 17 % 7) * 240 + (expert ? 1800 : 0);
        const std::uint64_t kib = expert ? 192 : 96 + (i * 7 % 3) * 32;
        layers[i] = {forward, forward * 2 + 320, kib * 1024, 16 * 1024, 0};
    }
    return layers;
}

} // namespace workload
