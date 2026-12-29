#pragma once

#include <cstddef>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#include <xmmintrin.h>
#endif

namespace ddr5 {

enum class Hint { T0, T1, T2, NTA, NONE };

struct Prefetch {
    Hint hint = Hint::NONE;
    std::size_t distance_lines = 0;

    constexpr Prefetch effective() const noexcept {
        return hint == Hint::NONE || distance_lines == 0 ? Prefetch{} : *this;
    }

    friend constexpr bool operator==(Prefetch, Prefetch) = default;
};

inline void prefetch(const void* address, Hint hint) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
    const auto* p = static_cast<const char*>(address);
    switch (hint) {
    case Hint::T0:   _mm_prefetch(p, _MM_HINT_T0); break;
    case Hint::T1:   _mm_prefetch(p, _MM_HINT_T1); break;
    case Hint::T2:   _mm_prefetch(p, _MM_HINT_T2); break;
    case Hint::NTA:  _mm_prefetch(p, _MM_HINT_NTA); break;
    case Hint::NONE: break;
    }
#else
    (void)address;
    (void)hint;
#endif
}

} // namespace ddr5
