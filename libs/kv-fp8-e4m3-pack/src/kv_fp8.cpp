// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#if KV_FP8_HAS_AVX2 && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace kv_fp8 {
namespace {

#if KV_FP8_HAS_AVX2
bool cpu_has_avx2() noexcept {
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((registers[2] & avx_osxsave) != avx_osxsave) return false;
    if ((_xgetbv(0) & 6) != 6) return false; // OS saves both XMM and YMM
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include the OS vector state check in this CPUID feature.
    return __builtin_cpu_supports("avx2");
#endif
}
#endif

} // namespace

Backend selected_backend(Backend requested) noexcept {
#if KV_FP8_HAS_AVX2
    static const bool available = cpu_has_avx2();
    if (requested != Backend::Scalar && available) return Backend::AVX2;
#else
    (void)requested;
#endif
    return Backend::Scalar;
}

template<std::size_t B>
void pack_fp32_to_fp8_block(const float* input, Block<B>& output,
                            [[maybe_unused]] Backend backend) noexcept {
#if KV_FP8_HAS_AVX2
    if (selected_backend(backend) == Backend::AVX2) {
        output.scale = detail::pack_avx2(input, output.data, B);
        return;
    }
#endif
    std::uint32_t largest = 0;
    for (std::size_t i = 0; i < B; ++i) {
        const auto mag = std::bit_cast<std::uint32_t>(input[i]) & 0x7fffffffu;
        if (mag < 0x7f800000u && mag > largest) largest = mag;
    }
    output.scale = detail::block_scale(std::bit_cast<float>(largest));
    for (std::size_t i = 0; i < B; ++i) {
        output.data[i] = fp32_to_e4m3fn(input[i] / output.scale);
    }
}

template<std::size_t B>
void unpack_fp8_block_to_fp32(const Block<B>& input, float* output,
                              [[maybe_unused]] Backend backend) noexcept {
#if KV_FP8_HAS_AVX2
    if (selected_backend(backend) == Backend::AVX2) {
        detail::unpack_avx2(input.data, input.scale, output, B);
        return;
    }
#endif
    for (std::size_t i = 0; i < B; ++i) {
        output[i] = e4m3fn_lut[input.data[i]] * input.scale;
    }
}

template<std::size_t B>
float dot_fp32_fp8_block(const float* query, const Block<B>& key,
                         [[maybe_unused]] Backend backend) noexcept {
#if KV_FP8_HAS_AVX2
    if (selected_backend(backend) == Backend::AVX2) {
        return detail::dot_avx2(query, key.data, key.scale, B);
    }
#endif
    // Match the eight independent AVX2 lanes and its reduction tree exactly.
    float sums[8]{};
    for (std::size_t i = 0; i < B; ++i) {
        const float decoded = e4m3fn_lut[key.data[i]] * key.scale;
        sums[i % 8] += query[i] * decoded;
    }
    const float even = (sums[0] + sums[4]) + (sums[2] + sums[6]);
    const float odd  = (sums[1] + sums[5]) + (sums[3] + sums[7]);
    return detail::canonical_score(even + odd);
}

// Only the two public block layouts have compiled kernels.
template void pack_fp32_to_fp8_block(const float*, Block<32>&, Backend) noexcept;
template void pack_fp32_to_fp8_block(const float*, Block<64>&, Backend) noexcept;
template void unpack_fp8_block_to_fp32(const Block<32>&, float*, Backend) noexcept;
template void unpack_fp8_block_to_fp32(const Block<64>&, float*, Backend) noexcept;
template float dot_fp32_fp8_block(const float*, const Block<32>&, Backend) noexcept;
template float dot_fp32_fp8_block(const float*, const Block<64>&, Backend) noexcept;

} // namespace kv_fp8
