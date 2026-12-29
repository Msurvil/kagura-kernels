#pragma once

#include <vnni_iq/gemv.hpp>

namespace vnni_iq::detail {

alignas(32) inline constexpr std::int8_t pair_a[8]{-1, 1, 0, 0, -1, 1, -1, 1};
alignas(32) inline constexpr std::int8_t pair_b[8]{0, 0, -1, 1, -1, 1, 1, -1};
alignas(32) inline constexpr std::int8_t two[4]{-3, -1, 1, 3};
alignas(32) inline constexpr std::int8_t three[8]{-11, -6, -3, -1, 1, 3, 6, 11};

// Only complete K blocks reach these functions. The caller owns the suffix.
struct Slice {
    const std::uint8_t* weights;
    const std::uint8_t* activations;
    std::int32_t* output;
    std::size_t weight_stride;
    std::size_t columns;
    std::size_t tokens;
};
using Kernel = void (*)(const Slice&) noexcept;
using Lookup = Kernel (*)(Format, unsigned, unsigned) noexcept;
Kernel avx2_kernel(Format, unsigned, unsigned) noexcept;
Kernel vnni_kernel(Format, unsigned, unsigned) noexcept;

// Private entry points for parity tests and the intentionally spilling control.
Kernel forced_avx2(Format, unsigned, unsigned) noexcept;
Kernel forced_vnni(Format, unsigned, unsigned) noexcept;
Status forced(Format, const Problem&, Backend, unsigned, unsigned) noexcept;

} // namespace vnni_iq::detail
