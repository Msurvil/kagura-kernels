#include "dedup_chk/hash.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace dedup_chk {
namespace {

template<std::size_t N, class Process>
void absorb(std::array<std::byte, N>& pending, std::uint64_t& size,
            std::span<const std::byte> bytes, Process process) noexcept {
    if (bytes.empty()) {
        return;
    }
    const auto used = static_cast<std::size_t>(size % N);
    size += bytes.size();
    if (used != 0) {
        const auto count = std::min(N - used, bytes.size());
        std::memcpy(pending.data() + used, bytes.data(), count);
        if (used + count != N) {
            return;
        }
        process(pending.data());
        bytes = bytes.subspan(count);
    }
    while (bytes.size() >= N) {
        process(bytes.data());
        bytes = bytes.subspan(N);
    }
    if (!bytes.empty()) {
        std::memcpy(pending.data(), bytes.data(), bytes.size());
    }
}

constexpr std::array<std::uint32_t, 64> round_constants{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

constexpr std::uint64_t p1 = 11400714785074694791ULL;
constexpr std::uint64_t p2 = 14029467366897019727ULL;
constexpr std::uint64_t p3 = 1609587929392839161ULL;
constexpr std::uint64_t p4 = 9650029242287828579ULL;
constexpr std::uint64_t p5 = 2870177450012600261ULL;

template<class T>
T little_word(const std::byte* bytes) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        T value;
        std::memcpy(&value, bytes, sizeof(T));
        return value;
    } else {
        T value = 0;
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            value |= std::to_integer<T>(bytes[i]) << (8 * i);
        }
        return value;
    }
}

std::uint64_t mix_lane(std::uint64_t lane, std::uint64_t value) noexcept {
    return std::rotl(lane + value * p2, 31) * p1;
}

} // namespace

void Sha256::compress(const std::byte* block) noexcept {
    std::array<std::uint32_t, 64> words;
    for (std::size_t i = 0; i < 16; ++i) {
        const auto* p = block + 4 * i;
        words[i] = (std::to_integer<std::uint32_t>(p[0]) << 24)
                 | (std::to_integer<std::uint32_t>(p[1]) << 16)
                 | (std::to_integer<std::uint32_t>(p[2]) << 8)
                 |  std::to_integer<std::uint32_t>(p[3]);
    }
    for (std::size_t i = 16; i < words.size(); ++i) {
        const auto x = words[i - 15];
        const auto y = words[i - 2];
        const auto s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const auto s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    auto [a, b, c, d, e, f, g, h] = state_;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const auto choose = (e & f) ^ (~e & g);
        const auto majority = (a & b) ^ (a & c) ^ (b & c);
        const auto upper = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const auto lower = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const auto t = h + upper + choose + round_constants[i] + words[i];
        h = g;
        g = f;
        f = e;
        e = d + t;
        d = c;
        c = b;
        b = a;
        a = t + lower + majority;
    }
    const std::array result{a, b, c, d, e, f, g, h};
    for (std::size_t i = 0; i < state_.size(); ++i) {
        state_[i] += result[i];
    }
}

void Sha256::update(std::span<const std::byte> bytes) {
    if (bytes.size() > std::numeric_limits<std::uint64_t>::max() / 8 - size_) {
        throw std::length_error("SHA-256 message exceeds the 64-bit bit count");
    }
    absorb(pending_, size_, bytes, [this](const auto* p) { compress(p); });
}

Sha256::Digest Sha256::digest() const noexcept {
    auto copy = *this;
    auto& block = copy.pending_;
    auto used = static_cast<std::size_t>(size_ % block.size());
    block[used++] = std::byte{0x80};
    if (used > 56) {
        std::fill(block.data() + used, block.data() + 64, std::byte{});
        copy.compress(block.data());
        used = 0;
    }
    std::fill(block.data() + used, block.data() + 56, std::byte{});
    for (unsigned i = 0; i < 8; ++i) {
        block[63 - i] = static_cast<std::byte>((size_ * 8) >> (8 * i));
    }
    copy.compress(block.data());
    Digest bytes;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>(copy.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return bytes;
}

Fast64::Fast64(std::uint64_t seed) noexcept
    : lanes_{seed + p1 + p2, seed + p2, seed, seed - p1} {}

void Fast64::stripe(const std::byte* block) noexcept {
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        lanes_[i] = mix_lane(lanes_[i], little_word<std::uint64_t>(block + 8 * i));
    }
}

void Fast64::update(std::span<const std::byte> bytes) noexcept {
    absorb(pending_, size_, bytes, [this](const auto* p) { stripe(p); });
}

std::uint64_t Fast64::digest() const noexcept {
    auto h = lanes_[2] + p5;
    if (size_ >= 32) {
        h = std::rotl(lanes_[0], 1) + std::rotl(lanes_[1], 7)
          + std::rotl(lanes_[2], 12) + std::rotl(lanes_[3], 18);
        for (const auto lane : lanes_) {
            h = (h ^ mix_lane(0, lane)) * p1 + p4;
        }
    }
    h += size_;
    const auto count = static_cast<std::size_t>(size_ % pending_.size());
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        h ^= mix_lane(0, little_word<std::uint64_t>(pending_.data() + i));
        h = std::rotl(h, 27) * p1 + p4;
    }
    if (i + 4 <= count) {
        h ^= little_word<std::uint32_t>(pending_.data() + i) * p1;
        h = std::rotl(h, 23) * p2 + p3;
        i += 4;
    }
    for (; i < count; ++i) {
        h ^= std::to_integer<std::uint64_t>(pending_[i]) * p5;
        h = std::rotl(h, 11) * p1;
    }
    h ^= h >> 33;
    h *= p2;
    h ^= h >> 29;
    h *= p3;
    return h ^ (h >> 32);
}

} // namespace dedup_chk
