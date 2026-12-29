#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>

using namespace draft_sparse_gumbel_top64;

int main() {
    const std::array<std::byte, 9> crc_input{
        std::byte{'1'}, std::byte{'2'}, std::byte{'3'}, std::byte{'4'}, std::byte{'5'},
        std::byte{'6'}, std::byte{'7'}, std::byte{'8'}, std::byte{'9'}};
    require_test(packet_crc32c(crc_input) == 0xe3069283U, "CRC32C reference vector");
    const std::array<float, 5> probabilities{0.02F, 0.08F, 0.15F, 0.25F, 0.50F};
    const auto packet = make_probability_packet(probabilities, 1.25F, 42, 5);
    auto bytes = encode_packet(packet);
    bytes[bytes.size() / 2U] ^= std::byte{0x01};
    bool rejected = false;
    try {
        (void)decode_packet(bytes);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require_test(rejected, "corrupt packet rejection");
    bytes = encode_packet(packet);
    bytes.pop_back();
    rejected = false;
    try {
        (void)decode_packet(bytes);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require_test(rejected, "truncated packet rejection");
    return 0;
}
