#include "fixture.hpp"

#include <algorithm>

using namespace ortho_lora;

namespace {
void corrupt(std::size_t index, unsigned value) {
    auto data = test::fixture();
    data[index] = static_cast<std::byte>(value);
    REJECT(decode_gguf(data));
}
} // namespace

int main() {
    const auto good = test::fixture();
    for (std::size_t n = 0; n < good.size(); ++n)
        REJECT(decode_gguf(std::span(good).first(n)));

    corrupt(0, 'F');       // Magic
    corrupt(4, 2);         // Version
    corrupt(8, 0);         // Empty
    corrupt(8, 3);         // Odd count
    corrupt(15, 255);      // Impossible count
    corrupt(23, 255);
    corrupt(31, 255);      // String length
    corrupt(32, 'x');      // Missing architecture
    corrupt(52, 4);        // Wrong architecture type
    corrupt(64, 0);
    corrupt(65, 0xf5);     // Invalid UTF-8
    corrupt(101, 'x');     // Wrong general.type
    corrupt(116, 'g');     // Invalid key
    corrupt(140, 'x');     // Wrong adapter.type
    corrupt(170, 8);       // Alpha type
    corrupt(177, 127);     // NaN alpha
    corrupt(203, 6);
    corrupt(207, 0);       // Zero alignment
    corrupt(207, 7);
    corrupt(218, 255);     // Tensor name length
    corrupt(219, 0);
    corrupt(222, 0x80);
    corrupt(244, 'c');     // Wrong suffix
    corrupt(245, 3);       // Dimension count
    corrupt(249, 0);       // Empty dimension
    corrupt(256, 255);     // Product overflow
    corrupt(265, 2);       // Unsupported tensor type
    corrupt(269, 1);       // Unaligned
    corrupt(285, 'x');     // Missing partner
    corrupt(310, 'a');     // Duplicate tensor
    corrupt(315, 3);       // Unequal ranks
    corrupt(335, 0);       // Overlap
    corrupt(335, 64);      // Past EOF
    corrupt(355, 127);     // Infinite value

    auto data = good;
    std::copy_n(data.begin() + 77, 12, data.begin() + 116);
    REJECT(decode_gguf(data)); // Duplicate key
    data = good;
    std::fill_n(data.begin() + 335, 8, std::byte{255});
    data[335] = std::byte{224};
    data[323] = std::byte{4};
    REJECT(decode_gguf(data)); // Aligned offset plus length wraps
    data = good;
    data.push_back(std::byte{0});
    REJECT(decode_gguf(data));
    data = good;
    data[186] = std::byte{'x'};
    data[203] = std::byte{9};
    data[207] = std::byte{12};
    std::fill_n(data.begin() + 211, 8, std::byte{255});
    REJECT(decode_gguf(data)); // Overflow in an extension array
}
