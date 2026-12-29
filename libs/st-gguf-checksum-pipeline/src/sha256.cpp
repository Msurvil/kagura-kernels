#include <stgguf/sha256.hpp>
#include <algorithm>
#include <bit>
#include <cstring>

namespace stgguf {
namespace {
constexpr std::uint32_t round_constant[] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};
}

void Sha256::compress(const std::uint8_t* data) noexcept {
    using std::rotr;
    std::uint32_t words[64];
    for (int i = 0; i < 16; ++i, data += 4) {
        words[i] = (std::uint32_t{data[0]} << 24) | (std::uint32_t{data[1]} << 16)
                 | (std::uint32_t{data[2]} << 8) | data[3];
    }
    for (int i = 16; i < 64; ++i) {
        auto x = words[i - 15], y = words[i - 2];
        auto s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
        auto s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; ++i) {
        auto mix = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        auto choose = (e & f) ^ (~e & g);
        auto t = h + mix + choose + round_constant[i] + words[i];
        auto majority = (a & b) ^ (c & (a ^ b));
        auto u = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        h = g; g = f; f = e; e = d + t;
        d = c; c = b; b = a; a = t + u + majority;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::update(std::span<const std::uint8_t> input) noexcept {
    auto used = static_cast<std::size_t>(bytes_ % 64);
    bytes_ += input.size();
    if (used && !input.empty()) {
        auto take = std::min(input.size(), 64 - used);
        std::memcpy(block_.data() + used, input.data(), take);
        input = input.subspan(take);
        if (used + take == 64) compress(block_.data());
    }
    while (input.size() >= 64) {
        compress(input.data());
        input = input.subspan(64);
    }
    if (!input.empty()) std::memcpy(block_.data(), input.data(), input.size());
}

Digest Sha256::digest() const noexcept {
    auto copy = *this;
    auto n = static_cast<std::size_t>(bytes_ % 64);
    copy.block_[n++] = 0x80;
    std::fill(copy.block_.begin() + n, copy.block_.end(), 0);
    if (n > 56) {
        copy.compress(copy.block_.data());
        copy.block_.fill(0);
    }
    for (unsigned i = 0; i < 8; ++i)
        copy.block_[63 - i] = static_cast<std::uint8_t>((bytes_ * 8) >> (8 * i));
    copy.compress(copy.block_.data());
    Digest result;
    for (unsigned i = 0; i < 32; ++i)
        result[i] = static_cast<std::uint8_t>(copy.state_[i / 4] >> (24 - 8 * (i % 4)));
    return result;
}

std::array<char, 64> hex_digest(const Digest& digest) noexcept {
    constexpr char digits[] = "0123456789abcdef";
    std::array<char, 64> result;
    for (std::size_t i = 0; i < digest.size(); ++i) {
        result[2 * i] = digits[digest[i] >> 4];
        result[2 * i + 1] = digits[digest[i] & 15];
    }
    return result;
}
} // namespace stgguf
