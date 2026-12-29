#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kvextend {

using Byte = std::uint8_t;
using Token = std::uint32_t;
using Digest = std::array<Byte, 32>;

// Incremental SHA-256. Taking a digest leaves the unfinished stream intact.
class Sha256 {
public:
    void update(std::span<const Byte> bytes);
    [[nodiscard]] Digest digest() const noexcept;

private:
    void compress(const Byte* block) noexcept;

    std::array<std::uint32_t, 8> state_{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::array<Byte, 64> pending_{};
    std::uint64_t size_ = 0;
};

[[nodiscard]] Digest sha256(std::span<const Byte> bytes);
[[nodiscard]] std::uint32_t crc32c(std::span<const Byte> bytes) noexcept;
[[nodiscard]] std::uint64_t block_hash(std::span<const Token> tokens) noexcept;

} // namespace kvextend
