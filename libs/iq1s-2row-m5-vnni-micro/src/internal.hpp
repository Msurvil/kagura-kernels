// SPDX-License-Identifier: MIT
#pragma once
#include <iq1s/iq1s.hpp>

namespace iq1s::detail {
// Each kernel writes M contiguous results per row. For one row, b and out_b are null.
using Kernel = void (*)(const BlockIQ1S* a, const BlockIQ1S* b, const Q8_K* x,
                        std::size_t blocks, float* out_a, float* out_b) noexcept;
struct Kernels { Kernel one, two; };
Kernels select(Backend backend, std::size_t m) noexcept;
Kernels scalar(std::size_t m) noexcept;
#if IQ1S_X86
Kernels avx2(std::size_t m) noexcept;
Kernels vnni(std::size_t m) noexcept;
#endif

template<class Factory>
Kernels specialize(std::size_t m, Factory make) noexcept {
    switch (m) {
        case 1: return make.template operator()<1>();
        case 2: return make.template operator()<2>();
        case 3: return make.template operator()<3>();
        case 4: return make.template operator()<4>();
        case 5: return make.template operator()<5>();
        case 6: return make.template operator()<6>();
        case 7: return make.template operator()<7>();
        case 8: return make.template operator()<8>();
        default: return {};
    }
}
} // namespace iq1s::detail
