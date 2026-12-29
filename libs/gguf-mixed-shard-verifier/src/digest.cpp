#include "gsv/digest.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace gsv {
namespace {

using Word = std::uint32_t;

struct CrcTables {
    Word rows[8][256]{};
};

constexpr CrcTables crc_tables() {
    CrcTables result;
    auto& tables = result.rows;
    for (Word n = 0; n < 256; ++n) {
        Word c = n;
        for (int bit = 0; bit < 8; ++bit) {
            c = (c >> 1) ^ ((c & 1) ? 0x82f63b78u : 0u);
        }
        tables[0][n] = c;
    }
    for (std::size_t row = 1; row < 8; ++row) {
        for (Word n = 0; n < 256; ++n) {
            const Word c = tables[row - 1][n];
            tables[row][n] = tables[0][c & 255] ^ (c >> 8);
        }
    }
    return result;
}

constexpr auto crc_lookup = crc_tables();

Word load_be(const std::byte* p) noexcept {
    return (Word(p[0]) << 24) | (Word(p[1]) << 16) | (Word(p[2]) << 8) | Word(p[3]);
}

Word update_crc(Word c, std::span<const std::byte> bytes) noexcept {
    const auto& crc = crc_lookup.rows;
    while (bytes.size() >= 8) {
        const auto* p = bytes.data();
        const Word x = c ^ Word(p[0]) ^ (Word(p[1]) << 8) ^ (Word(p[2]) << 16) ^ (Word(p[3]) << 24);
        c = crc[7][x & 255] ^ crc[6][(x >> 8) & 255] ^ crc[5][(x >> 16) & 255] ^ crc[4][x >> 24]
          ^ crc[3][Word(p[4])] ^ crc[2][Word(p[5])] ^ crc[1][Word(p[6])] ^ crc[0][Word(p[7])];
        bytes = bytes.subspan(8);
    }
    for (auto b : bytes) {
        c = crc[0][(c ^ Word(b)) & 255] ^ (c >> 8);
    }
    return c;
}

constexpr Word rounds[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

std::string hex(std::span<const std::uint8_t> data) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(data.size() * 2);
    for (auto n : data) {
        result.push_back(digits[n >> 4]);
        result.push_back(digits[n & 15]);
    }
    return result;
}

} // namespace

void Hasher::compress(const std::byte* block) noexcept {
    Word w[64];
    for (unsigned i = 0; i < 16; ++i) {
        w[i] = load_be(block + 4 * i);
    }
    for (unsigned i = 16; i < 64; ++i) {
        const Word x = w[i - 15], y = w[i - 2];
        const Word s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const Word s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        w[i] = s0 + s1 + w[i - 7] + w[i - 16];
    }
    auto [a, b, c, d, e, f, g, h] = state_;
    for (unsigned i = 0; i < 64; ++i) {
        const Word choice = (e & f) ^ (~e & g);
        const Word majority = (a & b) ^ (c & (a ^ b));
        const Word t = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25))
                     + choice + rounds[i] + w[i];
        const Word u = majority + (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22));
        h = g;
        g = f;
        f = e;
        e = d + t;
        d = c;
        c = b;
        b = a;
        a = t + u;
    }
    const Word result[]{a, b, c, d, e, f, g, h};
    for (unsigned i = 0; i < 8; ++i) {
        state_[i] += result[i];
    }
}

void Hasher::update(std::span<const std::byte> bytes) noexcept {
    if (bytes.empty()) {
        return;
    }
    crc_ = update_crc(crc_, bytes);
    const auto used = static_cast<std::size_t>(length_ % 64);
    length_ += bytes.size();
    if (used != 0) {
        const auto n = std::min(64 - used, bytes.size());
        std::memcpy(buffer_.data() + used, bytes.data(), n);
        bytes = bytes.subspan(n);
        if (used + n == 64) {
            compress(buffer_.data());
        }
    }
    while (bytes.size() >= 64) {
        compress(bytes.data());
        bytes = bytes.subspan(64);
    }
    if (!bytes.empty()) {
        std::memcpy(buffer_.data(), bytes.data(), bytes.size());
    }
}

Digest Hasher::finish() const noexcept {
    Hasher copy = *this;
    auto& block = copy.buffer_;
    const auto used = static_cast<std::size_t>(length_ % 64);
    block[used] = std::byte{0x80};
    std::fill(block.begin() + used + 1, block.end(), std::byte{});
    if (used >= 56) {
        copy.compress(block.data());
        block.fill(std::byte{});
    }
    const auto bits = length_ * 8;
    for (unsigned i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<std::byte>((bits >> (i * 8)) & 255);
    }
    copy.compress(block.data());
    Digest result;
    result.crc32c = ~crc_;
    for (unsigned i = 0; i < 32; ++i) {
        result.sha256[i] = static_cast<std::uint8_t>(copy.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return result;
}

std::string hex_sha256(const Digest& digest) {
    return hex(digest.sha256);
}

std::string hex_crc32c(const Digest& digest) {
    const auto c = digest.crc32c;
    const std::uint8_t bytes[]{static_cast<std::uint8_t>(c >> 24), static_cast<std::uint8_t>(c >> 16),
                               static_cast<std::uint8_t>(c >> 8), static_cast<std::uint8_t>(c)};
    return hex(bytes);
}

} // namespace gsv
