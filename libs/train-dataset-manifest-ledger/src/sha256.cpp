#include "tdml/sha256.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tdml {
namespace {

constexpr std::array<std::uint32_t, 64> round_constants{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

std::uint8_t hex_value(char c) {
    if (c >= '0' && c <= '9') return static_cast<std::uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<std::uint8_t>(c - 'a' + 10);
    throw std::invalid_argument("Expected lowercase hexadecimal digit");
}

} // namespace

void Sha256::compress(const std::byte* block) noexcept {
    std::array<std::uint32_t, 64> w;
    for (std::size_t i = 0; i < 16; ++i) {
        const auto* p = block + 4 * i;
        w[i] = (std::to_integer<std::uint32_t>(p[0]) << 24)
             | (std::to_integer<std::uint32_t>(p[1]) << 16)
             | (std::to_integer<std::uint32_t>(p[2]) << 8)
             | std::to_integer<std::uint32_t>(p[3]);
    }
    for (std::size_t i = 16; i < w.size(); ++i) {
        const auto x = w[i - 15];
        const auto y = w[i - 2];
        const auto s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const auto s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    auto [a, b, c, d, e, f, g, h] = state_;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const auto sum_e = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const auto choice = (e & f) ^ (~e & g);
        const auto t1 = h + sum_e + choice + round_constants[i] + w[i];
        const auto sum_a = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const auto majority = (a & b) ^ (b & c) ^ (a & c);
        const auto t2 = sum_a + majority;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    const std::array work{a, b, c, d, e, f, g, h};
    for (std::size_t i = 0; i < work.size(); ++i) state_[i] += work[i];
}

void Sha256::update(std::span<const std::byte> bytes) {
    if (bytes.empty()) return;
    if (bytes.size() > std::numeric_limits<std::uint64_t>::max() / 8 - size_) {
        throw std::length_error("SHA-256 message exceeds the 64-bit bit count");
    }
    const auto used = static_cast<std::size_t>(size_ % buffer_.size());
    size_ += bytes.size();
    if (used != 0) {
        const auto n = std::min(buffer_.size() - used, bytes.size());
        std::memcpy(buffer_.data() + used, bytes.data(), n);
        if (used + n < buffer_.size()) return;
        compress(buffer_.data());
        bytes = bytes.subspan(n);
    }
    while (bytes.size() >= buffer_.size()) {
        compress(bytes.data());
        bytes = bytes.subspan(buffer_.size());
    }
    if (!bytes.empty()) std::memcpy(buffer_.data(), bytes.data(), bytes.size());
}

void Sha256::update(std::string_view bytes) {
    update(std::as_bytes(std::span{bytes.data(), bytes.size()}));
}

Digest Sha256::digest() const noexcept {
    Sha256 last = *this;
    auto& data = last.buffer_;
    auto used = static_cast<std::size_t>(size_ % data.size());
    data[used++] = std::byte{0x80};
    std::fill(data.begin() + used, data.end(), std::byte{});
    if (used > 56) {
        last.compress(data.data());
        data.fill(std::byte{});
    }
    for (unsigned i = 0; i < 8; ++i) {
        data[63 - i] = static_cast<std::byte>((size_ * 8) >> (8 * i));
    }
    last.compress(data.data());

    Digest result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<std::uint8_t>(last.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return result;
}

Digest sha256(std::span<const std::byte> bytes) {
    Sha256 hash;
    hash.update(bytes);
    return hash.digest();
}

Digest sha256(std::string_view bytes) {
    return sha256(std::as_bytes(std::span{bytes.data(), bytes.size()}));
}

std::string to_hex(const Digest& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result(64, '0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
        result[2 * i] = digits[digest[i] >> 4];
        result[2 * i + 1] = digits[digest[i] & 15];
    }
    return result;
}

Digest digest_from_hex(std::string_view hex) {
    if (hex.size() != 64) throw std::invalid_argument("Expected 64 hexadecimal digits");
    Digest result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<std::uint8_t>((hex_value(hex[2 * i]) << 4) | hex_value(hex[2 * i + 1]));
    }
    return result;
}

} // namespace tdml
