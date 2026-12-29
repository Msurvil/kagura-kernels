// SPDX-License-Identifier: MIT
#include "hash_kernel.hpp"

#include <algorithm>
#include <stdexcept>

#if defined(_MSC_VER)
#include <intrin.h>
#ifdef ENGRAM_HAS_AVX2
#include <immintrin.h>
#endif
#endif

namespace engram {
namespace {

struct Scalar {
    using Value = std::uint64_t;
    static constexpr std::size_t width = 1;
    static Value load(const Value* ptr) noexcept { return *ptr; }
    static void store(Value* ptr, Value x) noexcept { *ptr = x; }
    static Value broadcast(Value x) noexcept { return x; }
    static Value add(Value a, Value b) noexcept { return a + b; }
    template<int Bits>
    static Value fold(Value x) noexcept { return x ^ (x >> Bits); }
    static Value multiply(Value a, Value b) noexcept { return a * b; }
};

// Map the entire unsigned range to [0, rows) without division.
std::uint64_t map_row(std::uint64_t x, std::uint64_t rows) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    return __umulh(x, rows);
#elif defined(__SIZEOF_INT128__)
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(x) * rows) >> 64);
#else
    const std::uint64_t a = x >> 32, b = static_cast<std::uint32_t>(x);
    const std::uint64_t c = rows >> 32, d = static_cast<std::uint32_t>(rows);
    const auto middle = a * d + ((b * d) >> 32);
    return a * c + (middle >> 32) + ((b * c + static_cast<std::uint32_t>(middle)) >> 32);
#endif
}

} // namespace

bool avx2_available() noexcept {
#if !defined(ENGRAM_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

RollingHasher::RollingHasher(std::uint64_t table_rows, std::size_t heads,
                             HashBackend backend, std::uint64_t seed)
    : table_rows_(table_rows), heads_(heads), backend_(backend), kernel_(detail::advance<Scalar>) {
    if (table_rows == 0 || (heads != 4 && heads != 8)) {
        throw std::invalid_argument("Expected nonzero rows and 4 or 8 heads");
    }
    if (backend_ == HashBackend::automatic) {
        backend_ = avx2_available() ? HashBackend::avx2 : HashBackend::scalar;
    } else if (backend_ == HashBackend::avx2) {
        if (!avx2_available()) {
            throw std::invalid_argument("AVX2 unavailable in this build or on this CPU");
        }
    } else if (backend_ != HashBackend::scalar) {
        throw std::invalid_argument("Unknown hash backend");
    }
#ifdef ENGRAM_HAS_AVX2
    if (backend_ == HashBackend::avx2) {
        kernel_ = detail::advance_avx2;
    }
#endif
    for (std::size_t i = 0; i < heads; ++i) {
        const auto key = seed + 0x9e3779b97f4a7c15ULL * (i + 1);
        state_.initial[i] = detail::avalanche<Scalar>(key);
        state_.factor[i] = detail::avalanche<Scalar>(key ^ 0x6a09e667f3bcc909ULL) | 1ULL;
    }
}

void RollingHasher::reset() noexcept {
    length_ = 0;
    frame_.max_order = 0;
}

const HashFrame& RollingHasher::push(std::int32_t token) noexcept {
    length_ = std::min<std::size_t>(length_ + 1, 4);
    frame_.max_order = length_ < 2 ? 0 : length_;
    kernel_(state_, frame_, static_cast<std::uint32_t>(token), length_, heads_);
    for (std::size_t n = 2; n <= length_; ++n) {
        auto& output = frame_.orders[n - 2];
        for (std::size_t i = 0; i < heads_; ++i) {
            output.rows[i] = map_row(output.hashes[i], table_rows_);
        }
    }
    return frame_;
}

const HashFrame& RollingHasher::hash_window(std::span<const std::int32_t> tokens) noexcept {
    reset();
    for (const auto token : tokens.last(std::min<std::size_t>(tokens.size(), 4))) {
        (void)push(token);
    }
    return frame_;
}

} // namespace engram
