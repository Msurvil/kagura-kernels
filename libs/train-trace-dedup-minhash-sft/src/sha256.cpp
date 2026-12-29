#include "trace_dedup/content.hpp"

#include <bit>
#include <cstring>

namespace trace_dedup {
namespace {

using Word = std::uint32_t;
using State = std::array<Word, 8>;

constexpr Word round_constant[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

void compress(State& state, const unsigned char* block) noexcept {
    Word schedule[64];
    for (unsigned i = 0; i < 16; ++i) {
        const auto* p = block + 4 * i;
        schedule[i] = (Word{p[0]} << 24) | (Word{p[1]} << 16) | (Word{p[2]} << 8) | p[3];
    }
    for (unsigned i = 16; i < 64; ++i) {
        const auto x = schedule[i - 15];
        const auto y = schedule[i - 2];
        const auto s = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const auto t = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        schedule[i] = schedule[i - 16] + s + schedule[i - 7] + t;
    }

    auto [a, b, c, d, e, f, g, h] = state;
    for (unsigned i = 0; i < 64; ++i) {
        const auto choose = (e & f) ^ (~e & g);
        const auto majority = (a & b) ^ (b & c) ^ (a & c);
        const auto first = h + choose + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25))
                         + round_constant[i] + schedule[i];
        const auto second = majority + (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22));
        h = g;
        g = f;
        f = e;
        e = d + first;
        d = c;
        c = b;
        b = a;
        a = first + second;
    }
    const State delta{a, b, c, d, e, f, g, h};
    for (unsigned i = 0; i < 8; ++i) state[i] += delta[i];
}

} // namespace

Digest sha256(std::string_view bytes) noexcept {
    State state{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto bits = static_cast<std::uint64_t>(bytes.size()) * 8;
    while (bytes.size() >= 64) {
        compress(state, reinterpret_cast<const unsigned char*>(bytes.data()));
        bytes.remove_prefix(64);
    }

    std::array<unsigned char, 128> end{};
    if (!bytes.empty()) std::memcpy(end.data(), bytes.data(), bytes.size());
    end[bytes.size()] = 0x80;
    const std::size_t length = bytes.size() < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; ++i) {
        end[length - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    }
    compress(state, end.data());
    if (length == 128) compress(state, end.data() + 64);

    Digest digest{};
    for (unsigned i = 0; i < digest.size(); ++i) {
        digest[i] = static_cast<std::uint8_t>(state[i / 4] >> (24 - (i % 4) * 8));
    }
    return digest;
}

} // namespace trace_dedup
