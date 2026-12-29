#include "test_common.hpp"
#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <array>
#include <stdexcept>

using namespace draft_sparse_gumbel_top64;

int main() {
    const std::array<float, 3> sparse{0.0F, 1.0F, 0.0F};
    require_test(sample_gumbel_max(sparse, 1) == 1U, "zero-mass entries skipped");
    const auto result = sample_gumbel_top_k(sparse, 1, 64);
    require_test(result.count == 1U && result.vocab_ids[0] == 1U, "K clamped to support");
    const auto empty_packet = make_probability_packet(sparse, 1.0F, 7, 0);
    require_test(empty_packet.count == 0U && empty_packet.tail_mass == 1.0F,
                 "empty top packet");
    bool rejected = false;
    try {
        const std::array<float, 2> zero{0.0F, 0.0F};
        (void)sample_gumbel_max(zero, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require_test(rejected, "zero-mass distribution rejection");
    rejected = false;
    try {
        const std::array<float, 2> bad{-1.0F, 2.0F};
        (void)sample_gumbel_max(bad, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require_test(rejected, "negative probability rejection");
    rejected = false;
    try {
        ProbabilityPacket packet;
        packet.count = 1;
        packet.entries[0] = PacketEntry{4, float_to_fp16(0.5F)};
        packet.tail_mass = 0.5F;
        packet.temperature = 0.0F;
        (void)encode_packet(packet);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require_test(rejected, "invalid temperature rejection");
    return 0;
}
