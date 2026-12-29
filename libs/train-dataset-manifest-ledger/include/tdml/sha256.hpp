#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace tdml {

using Digest = std::array<std::uint8_t, 32>;

class Sha256 {
public:
    void update(std::span<const std::byte> bytes);
    void update(std::string_view bytes);
    [[nodiscard]] Digest digest() const noexcept;

private:
    void compress(const std::byte* block) noexcept;
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::byte, 64> buffer_{};
    std::uint64_t size_ = 0;
};

[[nodiscard]] Digest sha256(std::string_view bytes);
[[nodiscard]] Digest sha256(std::span<const std::byte> bytes);
[[nodiscard]] std::string to_hex(const Digest& digest);
[[nodiscard]] Digest digest_from_hex(std::string_view hex);

} // namespace tdml
