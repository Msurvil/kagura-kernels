#include "streamcopy/sha256.hpp"
#include "sha_blocks.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#define STREAMCOPY_X64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define STREAMCOPY_SHA_TARGET
#else
#include <cpuid.h>
#define STREAMCOPY_SHA_TARGET __attribute__((target("sha,ssse3")))
#endif
#endif

namespace streamcopy {
namespace {
using Word = std::uint32_t;
constexpr Word constants[64]{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

Word big_endian(const std::byte* p) noexcept {
    return (Word(p[0]) << 24) | (Word(p[1]) << 16) | (Word(p[2]) << 8) | Word(p[3]);
}

#ifdef STREAMCOPY_X64
bool cpu_supports_sha() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    if ((regs[2] & (1 << 9)) == 0) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 29)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 9)) &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));
#endif
}

STREAMCOPY_SHA_TARGET
void accelerated_blocks(detail::State& state, const std::byte* data,
                        std::size_t count) noexcept {
    // The rounds consume A,B,E,F and C,D,G,H from high to low lanes.
    const auto s = std::bit_cast<std::array<int, 8>>(state);
    auto abef = _mm_set_epi32(s[0], s[1], s[4], s[5]);
    auto cdgh = _mm_set_epi32(s[2], s[3], s[6], s[7]);
    const auto reverse = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);

    for (std::size_t i = 0; i < count; ++i, data += 64) {
        const auto left = abef;
        const auto right = cdgh;
        __m128i words[4];
        for (unsigned group = 0; group < 16; ++group) {
            const auto slot = group % 4;
            if (group < 4) {
                const auto p = reinterpret_cast<const __m128i*>(data + group * 16);
                words[slot] = _mm_shuffle_epi8(_mm_loadu_si128(p), reverse);
            } else {
                auto w = _mm_sha256msg1_epu32(words[slot], words[(slot + 1) % 4]);
                const auto last = words[(slot + 3) % 4];
                const auto lag7 = _mm_alignr_epi8(last, words[(slot + 2) % 4], 4);
                words[slot] = _mm_sha256msg2_epu32(_mm_add_epi32(w, lag7), last);
            }
            const auto k = reinterpret_cast<const __m128i*>(constants + group * 4);
            auto wk = _mm_add_epi32(words[slot], _mm_loadu_si128(k));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            wk = _mm_shuffle_epi32(wk, 0xee);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, wk);
        }
        abef = _mm_add_epi32(abef, left);
        cdgh = _mm_add_epi32(cdgh, right);
    }
    const auto l = std::bit_cast<std::array<Word, 4>>(abef);
    const auto r = std::bit_cast<std::array<Word, 4>>(cdgh);
    state = {l[3], l[2], r[3], r[2], l[1], l[0], r[1], r[0]};
}
#endif

} // namespace

void detail::scalar_blocks(State& state, const std::byte* data, std::size_t count) noexcept {
    for (std::size_t n = 0; n < count; ++n, data += 64) {
        Word w[64];
        for (unsigned i = 0; i < 16; ++i) w[i] = big_endian(data + 4 * i);
        for (unsigned i = 16; i < 64; ++i) {
            const Word x = w[i - 15], y = w[i - 2];
            const Word s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
            const Word s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
            w[i] = s1 + w[i - 7] + s0 + w[i - 16];
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (unsigned i = 0; i < 64; ++i) {
            const Word sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const Word choice = (e & f) ^ (~e & g);
            const Word t1 = h + sum1 + choice + constants[i] + w[i];
            const Word sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const Word majority = (a & b) ^ (a & c) ^ (b & c);
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + sum0 + majority;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

detail::Compressor detail::compressor() noexcept {
#ifdef STREAMCOPY_X64
    static const Compressor selected = cpu_supports_sha() ? accelerated_blocks : scalar_blocks;
    return selected;
#else
    return scalar_blocks;
#endif
}

void Sha256::update(std::span<const std::byte> bytes) {
    if (bytes.empty()) return;
    if (bytes.size() > max_bytes - size_) throw std::length_error("SHA-256 length limit");
    const auto used = static_cast<std::size_t>(size_ % 64);
    size_ += bytes.size();
    const auto compress = detail::compressor();
    if (used != 0) {
        const auto take = std::min(64 - used, bytes.size());
        std::memcpy(pending_.data() + used, bytes.data(), take);
        if (used + take < 64) return;
        compress(state_, pending_.data(), 1);
        bytes = bytes.subspan(take);
    }
    const auto blocks = bytes.size() / 64;
    if (blocks != 0) {
        compress(state_, bytes.data(), blocks);
        bytes = bytes.subspan(blocks * 64);
    }
    if (!bytes.empty()) std::memcpy(pending_.data(), bytes.data(), bytes.size());
}

Digest Sha256::digest() const noexcept {
    auto state = state_;
    std::byte padding[128]{};
    const auto used = static_cast<std::size_t>(size_ % 64);
    std::memcpy(padding, pending_.data(), used);
    padding[used] = std::byte{0x80};
    const unsigned length = used < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; ++i) {
        padding[length - 1 - i] = std::byte((size_ * 8) >> (i * 8));
    }
    detail::compressor()(state, padding, length / 64);
    Digest result{};
    for (unsigned i = 0; i < 32; ++i) {
        result[i] = std::byte(state[i / 4] >> (24 - (i % 4) * 8));
    }
    return result;
}

std::string hex(const Digest& digest) {
    constexpr char alphabet[] = "0123456789abcdef";
    std::string text(64, '0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
        const auto value = std::to_integer<unsigned>(digest[i]);
        text[2 * i] = alphabet[value >> 4];
        text[2 * i + 1] = alphabet[value & 15];
    }
    return text;
}

Digest parse_digest(std::string_view text) {
    if (text.size() != 64) throw std::invalid_argument("expected 64 hexadecimal digits");
    auto digit = [](char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
        throw std::invalid_argument("invalid SHA-256 digit");
    };
    Digest result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::byte(16 * digit(text[2*i]) + digit(text[2*i+1]));
    }
    return result;
}

} // namespace streamcopy
