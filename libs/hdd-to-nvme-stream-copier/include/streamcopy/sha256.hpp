#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace streamcopy {

using Digest = std::array<std::byte, 32>;

class Sha256 {
public:
    static constexpr std::uint64_t max_bytes = UINT64_MAX / 8;

    void update(std::span<const std::byte> bytes);
    [[nodiscard]] Digest digest() const noexcept;
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

private:
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::byte, 64> pending_{};
    std::uint64_t size_ = 0;
};

[[nodiscard]] std::string hex(const Digest& digest);
[[nodiscard]] Digest parse_digest(std::string_view text);

} // namespace streamcopy
