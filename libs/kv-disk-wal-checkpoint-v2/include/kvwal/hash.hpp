#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kvwal {

enum class HashMode { automatic, scalar };

bool avx2_enabled() noexcept;

// Non-cryptographic, endian-independent page fingerprint.
class Hash64 {
public:
    explicit Hash64(HashMode mode = HashMode::automatic) noexcept;
    void update(std::span<const std::byte> bytes) noexcept;
    [[nodiscard]] std::uint64_t digest() const noexcept;

private:
    using Round = void (*)(std::uint64_t*, const std::byte*, std::size_t) noexcept;
    Round round_;
    std::array<std::uint64_t, 4> lanes_;
    std::array<std::byte, 32> tail_{};
    std::uint64_t length_ = 0;
};

std::uint64_t hash64(std::span<const std::byte> bytes,
                     HashMode mode = HashMode::automatic) noexcept;
std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;

} // namespace kvwal
