#include <base_extractor/sha256.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

#if !defined(BASE_EXTRACTOR_PORTABLE_SHA) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#define BASE_EXTRACTOR_X86_SHA
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace base_extractor {
namespace {
using Word = std::uint32_t;
using State = std::array<Word, 8>;

constexpr Word constants[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

void portable(State& state, const unsigned char* data, std::size_t count) {
    for (; count != 0; --count, data += 64) {
        Word w[64];
        for (int i = 0; i < 16; ++i) {
            const auto* p = data + 4 * i;
            w[i] = (Word{p[0]} << 24) | (Word{p[1]} << 16) | (Word{p[2]} << 8) | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const auto x = w[i - 15], y = w[i - 2];
            const auto s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
            const auto s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (int i = 0; i < 64; ++i) {
            const auto sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const auto sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const auto t1 = h + sum1 + ((e & f) ^ (~e & g)) + constants[i] + w[i];
            const auto t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#ifdef BASE_EXTRACTOR_X86_SHA
bool has_sha() noexcept {
#ifdef _MSC_VER
    int cpu[4];
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return false;
    __cpuid(cpu, 1);
    if (!(cpu[2] & (1 << 9))) return false;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 29)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_SSSE3) &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));
#endif
}

// SHA-NI alternates two four-word state vectors. Keep the state in this
// representation across blocks and expand the schedule four words at a time.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("ssse3,sha")))
#endif
void hardware(State& state, const unsigned char* data, std::size_t count) {
    const auto reverse = _mm_set_epi8(12,13,14,15, 8,9,10,11, 4,5,6,7, 0,1,2,3);
    auto abcd = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data())), 0x1b);
    auto efgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data() + 4)), 0x1b);
    auto abef = _mm_unpackhi_epi64(efgh, abcd);
    auto cdgh = _mm_unpacklo_epi64(efgh, abcd);
    for (; count != 0; --count, data += 64) {
        const auto first = abef, second = cdgh;
        __m128i w[4];
        for (int i = 0; i < 16; ++i) {
            auto& block = w[i % 4];
            if (i < 4) {
                block = _mm_shuffle_epi8(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(data + 16 * i)), reverse);
            } else {
                const auto last = w[(i + 3) % 4];
                const auto mid = _mm_alignr_epi8(last, w[(i + 2) % 4], 4);
                const auto partial = _mm_sha256msg1_epu32(block, w[(i + 1) % 4]);
                block = _mm_sha256msg2_epu32(_mm_add_epi32(partial, mid), last);
            }
            const auto k = _mm_loadu_si128(reinterpret_cast<const __m128i*>(constants + 4 * i));
            const auto words = _mm_add_epi32(block, k);
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, words);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_srli_si128(words, 8));
        }
        abef = _mm_add_epi32(first, abef);
        cdgh = _mm_add_epi32(second, cdgh);
    }
    abcd = _mm_unpackhi_epi64(cdgh, abef);
    efgh = _mm_unpacklo_epi64(cdgh, abef);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()), _mm_shuffle_epi32(abcd, 0x1b));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data() + 4), _mm_shuffle_epi32(efgh, 0x1b));
}
#endif
} // namespace

bool Sha256::accelerated() noexcept {
#ifdef BASE_EXTRACTOR_X86_SHA
    static const bool enabled = has_sha();
    return enabled;
#else
    return false;
#endif
}

void Sha256::blocks(const unsigned char* input, std::size_t count) {
#ifdef BASE_EXTRACTOR_X86_SHA
    if (accelerated()) return hardware(state_, input, count);
#endif
    portable(state_, input, count);
}

void Sha256::update(std::string_view bytes) {
    if (bytes.empty()) return;
    if (bytes.size() > std::numeric_limits<std::uint64_t>::max() / 8 - size_) {
        throw std::length_error("SHA-256 message exceeds 64-bit bit count");
    }
    const auto used = static_cast<std::size_t>(size_ % 64);
    size_ += bytes.size();
    auto* p = reinterpret_cast<const unsigned char*>(bytes.data());
    auto left = bytes.size();
    if (used != 0) {
        const auto take = std::min(64 - used, left);
        std::memcpy(tail_.data() + used, p, take);
        if (used + take < 64) return;
        blocks(tail_.data(), 1);
        p += take;
        left -= take;
    }
    if (left >= 64) {
        blocks(p, left / 64);
        p += left - left % 64;
        left %= 64;
    }
    if (left) std::memcpy(tail_.data(), p, left);
}

std::string Sha256::hex() const {
    auto copy = *this;
    auto used = static_cast<std::size_t>(size_ % 64);
    auto& tail = copy.tail_;
    tail[used++] = 0x80;
    std::fill(tail.begin() + used, tail.end(), 0);
    if (used > 56) {
        copy.blocks(tail.data(), 1);
        tail.fill(0);
    }
    for (unsigned i = 0; i < 8; ++i) {
        tail[63 - i] = static_cast<unsigned char>((size_ * 8) >> (8 * i));
    }
    copy.blocks(tail.data(), 1);
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto word : copy.state_) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            result += digits[(word >> shift) & 15];
        }
    }
    return result;
}

std::string sha256(std::string_view bytes) {
    Sha256 hash;
    hash.update(bytes);
    return hash.hex();
}
} // namespace base_extractor
