// SPDX-License-Identifier: MIT
#include "trace_curator/curator.hpp"

#include <bit>
#include <cstring>

namespace trace_curator {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Byte = unsigned char;

// FIPS 180-4, sections 4.2.2 and 6.2.
constexpr U32 round_constants[] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

void compress(std::array<U32, 8>& state, const Byte* block) noexcept {
    U32 w[64];
    for (int i = 0; i < 16; ++i, block += 4) {
        w[i] = (U32(block[0]) << 24) | (U32(block[1]) << 16) | (U32(block[2]) << 8) | block[3];
    }
    for (int i = 16; i < 64; ++i) {
        const U32 x = w[i - 15], y = w[i - 2];
        w[i] = w[i - 16] + (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3))
             + w[i - 7] + (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
    }
    auto [a,b,c,d,e,f,g,h] = state;
    for (int i = 0; i < 64; ++i) {
        const U32 t = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25))
                    + ((e & f) ^ (~e & g)) + round_constants[i] + w[i];
        const U32 u = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22))
                    + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t; d = c; c = b; b = a; a = t + u;
    }
    const U32 delta[] = {a,b,c,d,e,f,g,h};
    for (int i = 0; i < 8; ++i) state[i] += delta[i];
}

// XXH3-64, unseeded. Fixed algorithm parameters, including the 192-byte secret.
constexpr Byte secret[] = {
    0xb8,0xfe,0x6c,0x39,0x23,0xa4,0x4b,0xbe,0x7c,0x01,0x81,0x2c,0xf7,0x21,0xad,0x1c,
    0xde,0xd4,0x6d,0xe9,0x83,0x90,0x97,0xdb,0x72,0x40,0xa4,0xa4,0xb7,0xb3,0x67,0x1f,
    0xcb,0x79,0xe6,0x4e,0xcc,0xc0,0xe5,0x78,0x82,0x5a,0xd0,0x7d,0xcc,0xff,0x72,0x21,
    0xb8,0x08,0x46,0x74,0xf7,0x43,0x24,0x8e,0xe0,0x35,0x90,0xe6,0x81,0x3a,0x26,0x4c,
    0x3c,0x28,0x52,0xbb,0x91,0xc3,0x00,0xcb,0x88,0xd0,0x65,0x8b,0x1b,0x53,0x2e,0xa3,
    0x71,0x64,0x48,0x97,0xa2,0x0d,0xf9,0x4e,0x38,0x19,0xef,0x46,0xa9,0xde,0xac,0xd8,
    0xa8,0xfa,0x76,0x3f,0xe3,0x9c,0x34,0x3f,0xf9,0xdc,0xbb,0xc7,0xc7,0x0b,0x4f,0x1d,
    0x8a,0x51,0xe0,0x4b,0xcd,0xb4,0x59,0x31,0xc8,0x9f,0x7e,0xc9,0xd9,0x78,0x73,0x64,
    0xea,0xc5,0xac,0x83,0x34,0xd3,0xeb,0xc3,0xc5,0x81,0xa0,0xff,0xfa,0x13,0x63,0xeb,
    0x17,0x0d,0xdd,0x51,0xb7,0xf0,0xda,0x49,0xd3,0x16,0x55,0x26,0x29,0xd4,0x68,0x9e,
    0x2b,0x16,0xbe,0x58,0x7d,0x47,0xa1,0xfc,0x8f,0xf8,0xb8,0xd1,0x7a,0xd0,0x31,0xce,
    0x45,0xcb,0x3a,0x8f,0x95,0x16,0x04,0x28,0xaf,0xd7,0xfb,0xca,0xbb,0x4b,0x40,0x7e
};
constexpr U64 p1 = 0x9e3779b185ebca87ULL, p2 = 0xc2b2ae3d27d4eb4fULL,
              p3 = 0x165667b19e3779f9ULL, p4 = 0x85ebca77c2b2ae63ULL,
              p5 = 0x27d4eb2f165667c5ULL;

U64 reverse64(U64 v) noexcept {
    v = ((v & 0x00ff00ff00ff00ffULL) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffULL);
    v = ((v & 0x0000ffff0000ffffULL) << 16) | ((v >> 16) & 0x0000ffff0000ffffULL);
    return std::rotl(v, 32);
}
U64 read64(const Byte* p) noexcept {
    U64 v;
    std::memcpy(&v, p, 8);
    if constexpr (std::endian::native == std::endian::big) return reverse64(v);
    return v;
}
U32 read32(const Byte* p) noexcept {
    return p[0] | (U32(p[1]) << 8) | (U32(p[2]) << 16) | (U32(p[3]) << 24);
}

// XOR the halves of a full product using only standard C++ integer operations.
U64 fold(U64 x, U64 y) noexcept {
    const U64 a = x >> 32, b = U32(x), c = y >> 32, d = U32(y);
    const U64 middle = a*d + ((b*d) >> 32);
    const U64 carry = (b*c + U32(middle)) >> 32;
    return (x*y) ^ (a*c + (middle >> 32) + carry);
}
U64 pair_hash(const Byte* p, const Byte* key) noexcept {
    return fold(read64(p) ^ read64(key), read64(p+8) ^ read64(key+8));
}
U64 finish(U64 v) noexcept {
    v = (v ^ (v >> 37)) * 0x165667919e3779f9ULL;
    return v ^ (v >> 32);
}
U64 tiny(const Byte* p, std::size_t n) noexcept {
    if (n > 8) {
        const U64 a = read64(p) ^ read64(secret+24) ^ read64(secret+32);
        const U64 b = read64(p+n-8) ^ read64(secret+40) ^ read64(secret+48);
        return finish(n + reverse64(a) + b + fold(a, b));
    }
    if (n >= 4) {
        U64 v = ((U64(read32(p)) << 32) | read32(p+n-4)) ^ read64(secret+8) ^ read64(secret+16);
        v ^= std::rotl(v, 49) ^ std::rotl(v, 24);
        v *= 0x9fb21c651e98df25ULL;
        v = (v ^ ((v >> 35) + n)) * 0x9fb21c651e98df25ULL;
        return v ^ (v >> 28);
    }
    U64 v = read64(secret+56) ^ read64(secret+64);
    if (n) {
        v = (U32(p[0]) << 16) | (U32(p[n/2]) << 24) | p[n-1] | (n << 8);
        v ^= read32(secret) ^ read32(secret+4);
    }
    v = (v ^ (v >> 33)) * p2;
    v = (v ^ (v >> 29)) * p3;
    return v ^ (v >> 32);
}
} // namespace

Digest sha256(std::string_view bytes) noexcept {
    std::array<U32, 8> state{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                             0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto p = reinterpret_cast<const Byte*>(bytes.data());
    auto n = bytes.size();
    while (n >= 64) {
        compress(state, p);
        p += 64;
        n -= 64;
    }
    Byte tail[128]{};
    if (n) std::memcpy(tail, p, n);
    tail[n] = 0x80;
    const int end = n < 56 ? 64 : 128;
    U64 bits = U64(bytes.size()) * 8;
    for (int i = 1; i <= 8; ++i, bits >>= 8) tail[end-i] = Byte(bits);
    compress(state, tail);
    if (end == 128) compress(state, tail+64);
    Digest result;
    for (unsigned i = 0; i < 32; ++i) result[i] = Byte(state[i/4] >> (24-8*(i%4)));
    return result;
}

U64 xxh3(std::string_view bytes) noexcept {
    const auto p = reinterpret_cast<const Byte*>(bytes.data());
    const auto n = bytes.size();
    if (n <= 16) return tiny(p, n);
    U64 total = n * p1;
    if (n <= 128) {
        for (std::size_t i = 0; i <= (n-1)/32; ++i) {
            total += pair_hash(p+16*i, secret+32*i);
            total += pair_hash(p+n-16*(i+1), secret+32*i+16);
        }
    } else if (n <= 240) {
        for (int i = 0; i < 128; i += 16) total += pair_hash(p+i, secret+i);
        total = finish(total);
        for (std::size_t i = 128; i+16 <= n; i += 16)
            total += pair_hash(p+i, secret+(i-128)+3);
        total += pair_hash(p+n-16, secret+119);
    } else {
        U64 lanes[] = {0xc2b2ae3d, p1, p2, p3, p4, 0x85ebca77, p5, 0x9e3779b1};
        const auto stripe = [&](const Byte* data, const Byte* key) {
            for (int i = 0; i < 8; ++i) {
                const U64 x = read64(data+8*i);
                const U64 y = x ^ read64(key+8*i);
                lanes[i^1] += x;
                lanes[i] += (y >> 32) * U32(y);
            }
        };
        for (std::size_t i = 0; i < (n-1)/64; ++i) {
            stripe(p+64*i, secret+8*(i%16));
            if (i%16 == 15) {
                for (int j = 0; j < 8; ++j) {
                    auto& x = lanes[j];
                    x = (x ^ (x >> 47) ^ read64(secret+128+8*j)) * 0x9e3779b1;
                }
            }
        }
        stripe(p+n-64, secret+121);
        for (int i = 0; i < 8; i += 2)
            total += fold(lanes[i] ^ read64(secret+11+8*i), lanes[i+1] ^ read64(secret+19+8*i));
    }
    return finish(total);
}

} // namespace trace_curator
