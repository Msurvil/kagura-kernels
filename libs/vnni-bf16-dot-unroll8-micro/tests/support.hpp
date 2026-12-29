#pragma once

#include "vnni/gemv.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <type_traits>

namespace test {

inline constexpr std::array kernels{
    vnni::kernel::scalar_fp64, vnni::kernel::avx2_1acc, vnni::kernel::unroll2,
    vnni::kernel::unroll4, vnni::kernel::unroll8, vnni::kernel::unroll8_2row,
    vnni::kernel::unroll8_4row
};

inline void check(bool valid, std::source_location site = std::source_location::current()) {
    if (!valid) {
        std::fprintf(stderr, "Check failed at %s:%u\n", site.file_name(),
                     static_cast<unsigned>(site.line()));
        std::abort();
    }
}

template<class T>
constexpr T encode(float x) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return x;
    } else {
        return vnni::bf16::from_float(x);
    }
}

inline float decode(float x) noexcept { return x; }
inline float decode(vnni::bf16 x) noexcept { return x.to_float(); }

struct generator {
    std::uint32_t state;

    float next() noexcept {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
};

} // namespace test
