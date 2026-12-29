#include "support.hpp"

using namespace test;

static std::uint32_t reference(std::span<const std::byte> data) {
    std::uint32_t result = 0xffffffffu;
    for (const auto byte : data) {
        result ^= std::to_integer<std::uint32_t>(byte);
        for (int i = 0; i != 8; ++i)
            result = result & 1 ? (result >> 1) ^ 0x82f63b78u : result >> 1;
    }
    return ~result;
}

int main() {
    CHECK(crc32c({}) == 0);
    constexpr std::string_view digits = "123456789";
    CHECK(crc32c(std::as_bytes(std::span(digits))) == 0xe3069283u);
    std::array<std::byte, 4144> bytes;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>((57 * i + i * i / 9) % 256);
    for (std::size_t offset = 0; offset < 16; ++offset) {
        for (std::size_t length = 0; length <= 271; ++length) {
            const auto view = std::span(bytes).subspan(offset, length);
            CHECK(crc32c(view) == reference(view));
        }
        const auto view = std::span(bytes).subspan(offset);
        CHECK(crc32c(view) == reference(view));
    }
}
