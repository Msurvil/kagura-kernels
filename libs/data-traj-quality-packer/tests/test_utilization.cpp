#include "support.hpp"

#include <cstdint>
#include <random>

namespace tp = traj_packer;

int main() {
    std::mt19937 random(12345);
    checks::Recorder recorder;
    tp::Pipeline mixed({{}, 1024}, recorder);
    std::uint64_t tokens = 0;
    for (std::uint32_t i = 0; i < 4096; ++i) {
        const auto length = 16u + static_cast<std::uint32_t>(random() % 1400);
        mixed.push(checks::Record(length, i).view());
        tokens += length;
    }
    const auto audit = mixed.finish();
    CHECK(audit.accepted_tokens == tokens && audit.accepted_count == 4096);
    CHECK(audit.utilization_pct() > 98.0 && audit.utilization_pct() <= 100.0);
    CHECK(tokens * 100 > 98 * audit.bin_count * audit.context);
    CHECK(audit.padding_savings_pct() > 99.0);

    // Every pair exceeds the context. A high fill rate is impossible here.
    checks::Recorder sparse;
    tp::Pipeline indivisible({{}, 8}, sparse);
    for (int i = 0; i < 8; ++i) indivisible.push(checks::Record(2049).view());
    const auto worst = indivisible.finish();
    CHECK(worst.accepted_tokens == 8 * 2049 && worst.bin_count == 8);
    CHECK(worst.utilization_pct() == 100.0 * 2049 / 4096);
    CHECK(worst.padding_savings_pct() == 0.0);
    return 0;
}
