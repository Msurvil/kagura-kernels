#include "kvextend/hash.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace kvextend {
namespace {

using Word = std::uint32_t;

constexpr std::array<Word, 64> round_constants{
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

constexpr auto crc_table = [] {
    std::array<Word, 256> values{};
    for (Word i = 0; i < values.size(); ++i) {
        Word v = i;
        for (int bit = 0; bit < 8; ++bit) {
            v = (v >> 1) ^ ((v & 1u) ? 0x82f63b78u : 0u);
        }
        values[i] = v;
    }
    return values;
}();

} // namespace

void Sha256::compress(const Byte* block) noexcept {
    Word w[64];
    for (int i = 0; i < 16; ++i) {
        const Byte* p = block + 4 * i;
        w[i] = (Word{p[0]} << 24) | (Word{p[1]} << 16) | (Word{p[2]} << 8) | p[3];
    }
    for (int i = 16; i < 64; ++i) {
        const Word x = w[i - 15];
        const Word y = w[i - 2];
        const Word s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const Word s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; ++i) {
        const Word choose = (e & f) ^ (~e & g);
        const Word majority = (a & b) ^ (a & c) ^ (b & c);
        const Word upper = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const Word lower = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const Word t = h + upper + choose + round_constants[i] + w[i];
        h = g;
        g = f;
        f = e;
        e = d + t;
        d = c;
        c = b;
        b = a;
        a = t + lower + majority;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(std::span<const Byte> bytes) {
    if (bytes.empty()) {
        return;
    }
    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max() / 8;
    if (bytes.size() > max_bytes - size_) {
        throw std::length_error("SHA-256 bit length exceeds 64 bits");
    }
    const auto used = static_cast<std::size_t>(size_ % 64);
    size_ += bytes.size();
    if (used != 0) {
        const auto take = std::min(bytes.size(), 64 - used);
        std::memcpy(pending_.data() + used, bytes.data(), take);
        if (used + take < 64) {
            return;
        }
        compress(pending_.data());
        bytes = bytes.subspan(take);
    }
    while (bytes.size() >= 64) {
        compress(bytes.data());
        bytes = bytes.subspan(64);
    }
    if (!bytes.empty()) {
        std::memcpy(pending_.data(), bytes.data(), bytes.size());
    }
}

Digest Sha256::digest() const noexcept {
    Sha256 copy = *this;
    auto& block = copy.pending_;
    auto pos = static_cast<std::size_t>(size_ % 64);
    block[pos++] = 0x80;
    if (pos > 56) {
        std::fill(block.begin() + pos, block.end(), Byte{0});
        copy.compress(block.data());
        pos = 0;
    }
    std::fill(block.begin() + pos, block.begin() + 56, Byte{0});
    for (int i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<Byte>((size_ * 8) >> (8 * i));
    }
    copy.compress(block.data());

    Digest out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<Byte>(copy.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return out;
}

Digest sha256(std::span<const Byte> bytes) {
    Sha256 stream;
    stream.update(bytes);
    return stream.digest();
}

std::uint32_t crc32c(std::span<const Byte> bytes) noexcept {
    Word crc = 0xffffffffu;
    for (Byte b : bytes) {
        crc = (crc >> 8) ^ crc_table[(crc ^ b) & 0xffu];
    }
    return ~crc;
}

std::uint64_t block_hash(std::span<const Token> tokens) noexcept {
    std::uint64_t value = 0x6a09e667f3bcc909ull ^ tokens.size();
    for (Token token : tokens) {
        value = (value ^ token) * 0x9e3779b185ebca87ull;
    }
    return value ^ (value >> 29);
}

} // namespace kvextend
