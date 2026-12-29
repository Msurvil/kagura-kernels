#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace gsv {

struct Digest {
    std::uint32_t crc32c{};
    std::array<std::uint8_t, 32> sha256{};
    bool operator==(const Digest&) const = default;
};

// Incremental CRC32C and SHA-256 over the same byte sequence.
class Hasher {
public:
    void update(std::span<const std::byte> bytes) noexcept;
    [[nodiscard]] Digest finish() const noexcept;

private:
    void compress(const std::byte* block) noexcept;
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::byte, 64> buffer_{};
    std::uint64_t length_{};
    std::uint32_t crc_{0xffffffffu};
};

[[nodiscard]] std::string hex_sha256(const Digest& digest);
[[nodiscard]] std::string hex_crc32c(const Digest& digest);

} // namespace gsv
