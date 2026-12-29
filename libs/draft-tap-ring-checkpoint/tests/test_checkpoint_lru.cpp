#include "test_support.hpp"

namespace tap_tests {
void test_lru() {
    draft_tap::TapRingCheckpoint ring(2, 1, 4, 700);
    for (std::uint64_t turn = 1; turn <= 12; ++turn) {
        ring.push(tap_tests::frame(4, static_cast<std::uint16_t>(turn)));
        ring.create_checkpoint(turn);
    }
    tap_tests::require(ring.checkpoint_bytes() <= ring.checkpoint_byte_budget(), "LRU exceeded byte budget");
    tap_tests::require(ring.checkpoint_count() < 12, "LRU did not evict old checkpoints");
    tap_tests::require(ring.has_checkpoint(12), "newest checkpoint was evicted");
    bool evicted = false;
    try { ring.restore_checkpoint(1); } catch (const std::out_of_range&) { evicted = true; }
    tap_tests::require(evicted, "old checkpoint remained restorable after eviction");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_lru); }
