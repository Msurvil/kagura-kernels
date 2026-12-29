#include "test_support.hpp"

namespace tap_tests {
void test_dedup() {
    draft_tap::TapRingCheckpoint ring(4, 1, 4);
    const auto repeated = tap_tests::frame(4, 77);
    ring.push(repeated); ring.push(repeated); ring.create_checkpoint(10);
    const std::size_t first_bytes = ring.checkpoint_delta_bytes(10);
    ring.push(repeated); ring.create_checkpoint(11);
    tap_tests::require(ring.checkpoint_delta_frames(10) == 2, "first delta frame count mismatch");
    tap_tests::require(ring.checkpoint_delta_frames(11) == 1, "second delta frame count mismatch");
    tap_tests::require(first_bytes == sizeof(draft_tap::quantized_word) * repeated.size(),
            "delta byte accounting mismatch");
    tap_tests::require(ring.checkpoint_bytes() < 1024, "content-addressed deduplication failed");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_dedup); }
