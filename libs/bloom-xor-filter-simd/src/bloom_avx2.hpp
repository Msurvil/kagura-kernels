// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#if defined(BXF_ENABLE_AVX2) && !defined(_M_ARM64EC) && \
    (defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define BXF_X86_AVX2 1

namespace bxf::detail {
void insert_avx2(std::uint32_t* words, std::uint64_t hash) noexcept;
bool contains_avx2(const std::uint32_t* words, std::uint64_t hash) noexcept;
} // namespace bxf::detail
#endif
