#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace base_extractor {

class Sha256 {
public:
    void update(std::string_view bytes);
    // Snapshot the digest without ending the stream.
    [[nodiscard]] std::string hex() const;
    static bool accelerated() noexcept;

private:
    std::array<std::uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<unsigned char, 64> tail_{};
    std::uint64_t size_ = 0;
    void blocks(const unsigned char* input, std::size_t count);
};

[[nodiscard]] std::string sha256(std::string_view bytes);

} // namespace base_extractor
