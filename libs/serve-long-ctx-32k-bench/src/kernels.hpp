#pragma once

#include <cstddef>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define LONGCTX_X86 1
#else
#define LONGCTX_X86 0
#endif

namespace longctx::detail {

inline float reduce(const float* v) noexcept {
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}

#if LONGCTX_X86
void avx2_rows(const float* query, const float* rows, float* scores,
               std::size_t count, std::size_t width) noexcept;
#endif

} // namespace longctx::detail
