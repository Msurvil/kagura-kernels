#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <cmath>
#include <vector>

using namespace draft_sparse_gumbel_top64;

int main() {
    constexpr std::size_t vocab_size = 131072;
    std::vector<float> probabilities(vocab_size, 1.0F);
    for (std::size_t i = 0; i < 64; ++i) {
        probabilities[i * 2048U] = 1000.0F - static_cast<float>(i);
    }
    const ProbabilityPacket original = make_probability_packet(probabilities, 0.75F,
                                                                0xfeedbeef12345678ULL);
    const auto bytes = encode_packet(original);
    require_test(bytes.size() < 360U, "compact packet size");
    const ProbabilityPacket decoded = decode_packet(bytes);
    require_test(decoded.count == original.count, "packet count round-trip");
    require_test(decoded.rng_seed == original.rng_seed, "seed round-trip");
    require_test(std::bit_cast<std::uint32_t>(decoded.temperature) ==
                     std::bit_cast<std::uint32_t>(original.temperature),
                 "temperature bit round-trip");
    require_test(std::bit_cast<std::uint32_t>(decoded.tail_mass) ==
                     std::bit_cast<std::uint32_t>(original.tail_mass),
                 "tail bit round-trip");
    for (std::size_t i = 0; i < decoded.count; ++i) {
        require_test(decoded.entries[i].vocab_id == original.entries[i].vocab_id,
                     "ID round-trip");
        require_test(decoded.entries[i].probability_fp16 == original.entries[i].probability_fp16,
                     "FP16 round-trip");
    }
    require_test(std::abs(packet_probability_sum(decoded) - 1.0F) <= 1.0e-3F,
                 "packet mass conservation");
    require_test(encode_packet(decoded) == bytes, "wire byte round-trip");
    return 0;
}
