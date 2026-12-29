#pragma once

#include <vnni/weighted_accum.hpp>

namespace vnni::detail {

template<class In, class Out>
using Convert = void (*)(const In*, Out*, std::size_t) noexcept;

template<class In>
using Accumulate = void (*)(Shape, const In*, const float*, float*) noexcept;

struct Kernels {
    Convert<std::uint16_t, float> bf16_to_f32;
    Convert<std::uint16_t, float> fp16_to_f32;
    Convert<float, std::uint16_t> f32_to_bf16;
    Convert<float, std::uint16_t> f32_to_fp16;
    Accumulate<std::uint16_t> accumulate_bf16;
    Accumulate<std::uint16_t> accumulate_fp16;
    Accumulate<float> accumulate_f32;
};

extern const Kernels scalar;
#if defined(VNNI_HAVE_SIMD)
extern const Kernels avx2;
extern const Kernels avx_vnni;
void narrow_bf16_vnni(const float*, std::uint16_t*, std::size_t) noexcept;
#endif

} // namespace vnni::detail
