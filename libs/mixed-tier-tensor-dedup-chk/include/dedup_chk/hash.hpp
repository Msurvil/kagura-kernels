#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace dedup_chk {

// digest() snapshots the current prefix. Further updates continue that prefix.
class Sha256 {
public:
    using Digest = std::array<std::byte, 32>;
    void update(std::span<const std::byte> bytes);
    [[nodiscard]] Digest digest() const noexcept;

private:
    void compress(const std::byte* block) noexcept;
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::byte, 64> pending_{};
    std::uint64_t size_ = 0;
};

// Streaming XXH64. Only a filter: a matching result needs a byte comparison.
class Fast64 {
public:
    explicit Fast64(std::uint64_t seed = 0) noexcept;
    void update(std::span<const std::byte> bytes) noexcept;
    [[nodiscard]] std::uint64_t digest() const noexcept;

private:
    void stripe(const std::byte* block) noexcept;
    std::array<std::uint64_t, 4> lanes_;
    std::array<std::byte, 32> pending_{};
    std::uint64_t size_ = 0;
};

} // namespace dedup_chk
