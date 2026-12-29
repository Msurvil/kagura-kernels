#pragma once

#include "fp_cvt/scalar.hpp"

#include <cstddef>

namespace fp_cvt {

enum class backend : std::uint8_t { automatic, scalar, avx2 };

constexpr std::size_t width(format f) noexcept {
    switch (f) {
    case format::fp32: return 4;
    case format::fp16:
    case format::bf16: return 2;
    case format::e4m3:
    case format::e5m2: return 1;
    }
    return 0;
}

// Includes F16C and OS support for saving the YMM registers.
[[nodiscard]] bool avx2_available() noexcept;

// Buffers must contain count elements of the corresponding storage_t, with
// no overlap. A false return leaves destination untouched.
[[nodiscard]] bool convert(format from, const void* source, format to, void* destination,
                           std::size_t count, backend path = backend::automatic) noexcept;

template<format To, format From>
[[nodiscard]] inline bool convert(const storage_t<From>* source, storage_t<To>* destination,
                                  std::size_t count, backend path = backend::automatic) noexcept {
    return convert(From, source, To, destination, count, path);
}

} // namespace fp_cvt
