#include "test_support.hpp"

namespace tap_tests {
void test_edges() {
    bool caught = false;
    try { draft_tap::TapRing bad(0, 1, 1); } catch (const std::invalid_argument&) { caught = true; }
    tap_tests::require(caught, "zero capacity was accepted");
    draft_tap::TapRing ring(2, 1, 2);
    caught = false;
    try { ring.push(tap_tests::frame(1, 1)); } catch (const std::invalid_argument&) { caught = true; }
    tap_tests::require(caught, "wrong frame width was accepted");
    caught = false;
    try { ring.rewind(1); } catch (const std::out_of_range&) { caught = true; }
    tap_tests::require(caught, "over-rewind was accepted");

    draft_tap::TapRingCheckpoint checkpoints(2, 1, 2, 1);
    checkpoints.push(tap_tests::frame(2, 3));
    caught = false;
    try { checkpoints.create_checkpoint(9); } catch (const std::length_error&) { caught = true; }
    tap_tests::require(caught, "over-budget checkpoint was accepted");
    tap_tests::require(!checkpoints.has_checkpoint(9), "failed checkpoint was retained");

    draft_tap::TapRingCheckpoint oversized(1, 1, 300, 500);
    oversized.push(tap_tests::frame(300, 8));
    caught = false;
    try { oversized.create_checkpoint(10); } catch (const std::length_error&) { caught = true; }
    tap_tests::require(caught, "physical block over budget was accepted");
    tap_tests::require(oversized.checkpoint_bytes() <= oversized.checkpoint_byte_budget(),
            "failed physical block exceeded the byte budget");

    draft_tap::TapRingCheckpoint duplicate(2, 1, 2);
    duplicate.create_checkpoint(4);
    caught = false;
    try { duplicate.create_checkpoint(4); } catch (const std::invalid_argument&) { caught = true; }
    tap_tests::require(caught, "duplicate checkpoint id was accepted");

    draft_tap::TapRingCheckpoint wrapped(2, 1, 2);
    const auto first = tap_tests::frame(2, 51);
    const auto second = tap_tests::frame(2, 52);
    const auto third = tap_tests::frame(2, 53);
    wrapped.push(first);
    wrapped.push(second);
    wrapped.create_checkpoint(20);
    wrapped.push(third);
    wrapped.create_checkpoint(21);
    wrapped.restore_checkpoint(21);
    std::vector<draft_tap::quantized_word> latest{second[0], second[1], third[0], third[1]};
    tap_tests::require_equal(wrapped.latest(2), latest, "checkpoint ring wrap restoration failed");
    wrapped.clear();
    tap_tests::require(wrapped.empty(), "clear did not empty the checkpoint ring");
    wrapped.create_checkpoint(22);
    wrapped.restore_checkpoint(22);
    tap_tests::require(wrapped.empty(), "empty checkpoint restoration failed");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_edges); }
