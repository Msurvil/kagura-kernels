// SPDX-License-Identifier: MIT
#include "bloom_xor_filter_simd.hpp"
#include "bloom_avx2.hpp"

#include <limits>
#include <stdexcept>

#if defined(BXF_X86_AVX2) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace bxf {
namespace {

bool detect_avx2() noexcept {
#if !defined(BXF_X86_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
}

std::uint32_t block_index(std::uint64_t key, std::size_t count) noexcept {
    return detail::reduce(detail::mix(key + 0x9e3779b97f4a7c15ULL),
                          static_cast<std::uint32_t>(count));
}

std::uint64_t lane_hash(std::uint64_t key) noexcept {
    return detail::mix(key + 0xd1b54a32d192ed03ULL);
}

// Words 0..7 hold the low halves of the lanes, words 8..15 the high halves.
template<bool Insert, class Word>
bool scalar(Word* words, std::uint64_t hash) noexcept {
    std::uint32_t match = 1;
    for (unsigned lane = 0; lane < 8; ++lane) {
        const auto offset = static_cast<unsigned>(hash >> (8 * lane));
        auto& word = words[lane + ((offset & 32U) >> 2)];
        if constexpr (Insert) {
            word |= std::uint32_t{1} << (offset & 31U);
        } else {
            match &= word >> (offset & 31U);
        }
    }
    return match != 0;
}

} // namespace

bool BlockedBloomFilter::avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

BlockedBloomFilter::BlockedBloomFilter(std::size_t expected_keys, Backend backend,
                                       std::size_t bits_per_key)
    : backend_(backend) {
    if (backend == Backend::Auto) {
        backend_ = avx2_available() ? Backend::AVX2 : Backend::Scalar;
    } else if (backend == Backend::AVX2 && !avx2_available()) {
        throw std::invalid_argument("AVX2 backend unavailable");
    } else if (backend != Backend::AVX2 && backend != Backend::Scalar) {
        throw std::invalid_argument("invalid Bloom backend");
    }
    if (bits_per_key == 0) {
        throw std::invalid_argument("bits_per_key must be positive");
    }
    if (expected_keys > (std::numeric_limits<std::size_t>::max)() / bits_per_key) {
        throw std::length_error("Bloom bit count overflow");
    }
    const auto bits = expected_keys * bits_per_key;
    const auto lines = bits == 0 ? 1 : 1 + (bits - 1) / 512;
    if (lines > (std::numeric_limits<std::uint32_t>::max)()) {
        throw std::length_error("too many Bloom blocks");
    }
    blocks_.resize(lines);
}

void BlockedBloomFilter::insert(std::uint64_t key) noexcept {
    if (blocks_.empty()) {
        return; // Moved-from filter.
    }
    auto* words = blocks_[block_index(key, blocks_.size())].words;
    const auto hash = lane_hash(key);
#ifdef BXF_X86_AVX2
    if (backend_ == Backend::AVX2) {
        detail::insert_avx2(words, hash);
        return;
    }
#endif
    scalar<true>(words, hash);
}

bool BlockedBloomFilter::contains(std::uint64_t key) const noexcept {
    if (blocks_.empty()) {
        return false;
    }
    const auto* words = blocks_[block_index(key, blocks_.size())].words;
    const auto hash = lane_hash(key);
#ifdef BXF_X86_AVX2
    if (backend_ == Backend::AVX2) {
        return detail::contains_avx2(words, hash);
    }
#endif
    return scalar<false>(words, hash);
}

} // namespace bxf
