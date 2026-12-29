#pragma once

#include "prefill/lse_merge.hpp"

namespace prefill::detail {

// The dispatcher and scalar path must be safe to execute on a baseline CPU.
struct Kernels {
    void (*load)(double*, const float*, std::size_t) noexcept;
    void (*add)(double*, const float*, std::size_t, double, double) noexcept;
    void (*combine)(double*, const double*, std::size_t, double, double) noexcept;
    void (*store)(float*, const double*, std::size_t) noexcept;
    void (*store_bf16)(BFloat16*, const double*, std::size_t) noexcept;
};

extern const Kernels scalar;
#if defined(PREFILL_HAVE_AVX2)
extern const Kernels avx2;
#endif

[[nodiscard]] const Kernels* select(Backend backend) noexcept;

} // namespace prefill::detail
