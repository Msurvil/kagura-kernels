#pragma once

#include <vnni_iq/dispatcher.hpp>

namespace vnni_iq::detail {

using Dot = float (*)(const std::byte*, std::span<const Q8K>) noexcept;
struct Kernels {
    Dot iq2;
    Dot iq1;
};

extern const Kernels scalar;
#if defined(VNNI_IQ_X86)
extern const Kernels avx2;
extern const Kernels avx_vnni;
#endif

} // namespace vnni_iq::detail
