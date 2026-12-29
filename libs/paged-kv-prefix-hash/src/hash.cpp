// SPDX-License-Identifier: MIT
#include "hash_detail.hpp"

#include <stdexcept>

#if defined(PAGED_KV_HAS_AVX2) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace paged_kv {
namespace {

BlockHash128 hash_scalar(BlockHash128 parent, std::span<const Token> tokens,
                         std::uint64_t salt) noexcept {
    auto a = detail::initial_a;
    auto b = detail::initial_b;
    for (std::size_t i = 0; i < tokens.size(); i += 8) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            // The earlier token always occupies the low half, on either endian.
            const auto j = i + 2 * lane;
            const auto pair = tokens[j] | (std::uint64_t{tokens[j + 1]} << 32);
            const auto x = a[lane] ^ pair;
            const auto y = b[lane] + pair;
            a[lane] = std::rotl(x, 27) + std::uint32_t(y) * (x >> 32);
            b[lane] = std::rotl(y, 39) ^ (std::uint32_t(x) * (y >> 32));
        }
    }
    return detail::finish(a, b, parent, tokens.size(), salt);
}

#ifdef PAGED_KV_HAS_AVX2
bool cpu_has_avx2() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}
#endif

} // namespace

bool avx2_available() noexcept {
#ifdef PAGED_KV_HAS_AVX2
    static const bool supported = cpu_has_avx2();
    return supported;
#else
    return false;
#endif
}

BlockHasher::BlockHasher(Backend backend) noexcept : kernel_(hash_scalar) {
#ifdef PAGED_KV_HAS_AVX2
    if (backend != Backend::Scalar && avx2_available()) kernel_ = detail::hash_avx2;
#else
    (void)backend;
#endif
}

Backend BlockHasher::backend() const noexcept {
    return kernel_ == hash_scalar ? Backend::Scalar : Backend::AVX2;
}

BlockHash128 BlockHasher::hash(BlockHash128 parent, std::span<const Token> tokens,
                               std::uint64_t salt) const {
    if (!detail::valid_page_size(tokens.size())) {
        throw std::invalid_argument("hash expects 16, 32 or 64 tokens");
    }
    return kernel_(parent, tokens, salt);
}

} // namespace paged_kv
