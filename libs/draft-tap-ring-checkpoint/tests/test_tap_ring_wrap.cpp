#include "test_support.hpp"

namespace tap_tests {
void test_wrap() {
    draft_tap::TapRing ring(3, 1, 2);
    const auto one = tap_tests::frame(2, 1);
    const auto two = tap_tests::frame(2, 2);
    const auto three = tap_tests::frame(2, 3);
    const auto four = tap_tests::frame(2, 4);
    const auto five = tap_tests::frame(2, 5);
    ring.push(one); ring.push(two); ring.push(three); ring.push(four); ring.push(five);
    std::vector<draft_tap::quantized_word> expected{four[0], four[1], five[0], five[1], three[0], three[1]};
    tap_tests::require_equal(ring.latest(3), std::span<const draft_tap::quantized_word>(
        std::vector<draft_tap::quantized_word>{three[0], three[1], four[0], four[1], five[0], five[1]}),
        "wrap latest mismatch");
    tap_tests::require_equal(ring.latest(2), std::span<const draft_tap::quantized_word>(
        std::vector<draft_tap::quantized_word>{four[0], four[1], five[0], five[1]}),
        "wrap latest subset mismatch");
    tap_tests::require_equal(ring.frame_at(0), three, "wrap frame_at mismatch");
    (void)expected;
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_wrap); }
