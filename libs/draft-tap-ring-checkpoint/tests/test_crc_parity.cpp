#include "test_support.hpp"

#include <array>

namespace tap_tests {
void test_crc() {
    const std::string text = "123456789";
    const auto bytes = std::as_bytes(std::span<const char>(text.data(), text.size()));
    tap_tests::require(draft_tap::crc32c(bytes) == 0xE3069283U, "CRC32C reference vector mismatch");
    const std::array<draft_tap::quantized_word, 4> words{0x0102, 0xA0B0, 0x0001, 0xFFFF};
    tap_tests::require(draft_tap::crc32c(std::span<const draft_tap::quantized_word>(words)) ==
                draft_tap::crc32c(std::as_bytes(std::span<const draft_tap::quantized_word>(words))),
            "word and byte CRC paths disagree");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_crc); }
