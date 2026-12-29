#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace stgguf {
using Digest = std::array<std::uint8_t, 32>;

class Sha256 {
public:
    void update(std::span<const std::uint8_t> input) noexcept;
    [[nodiscard]] Digest digest() const noexcept;
private:
    void compress(const std::uint8_t* data) noexcept;
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::uint64_t bytes_ = 0;
    std::array<std::uint8_t, 64> block_{};
};

[[nodiscard]] std::array<char, 64> hex_digest(const Digest& digest) noexcept;
} // namespace stgguf
