#include "test_support.hpp"

namespace tap_tests {
void test_basic() {
    draft_tap::TapRing ring(3, 2, 3);
    const auto a = tap_tests::frame(6, 10);
    const auto b = tap_tests::frame(6, 20);
    const auto c = tap_tests::frame(6, 30);
    ring.push(a);
    ring.push(b);
    ring.push(c);
    std::vector<draft_tap::quantized_word> expected;
    expected.insert(expected.end(), a.begin(), a.end());
    expected.insert(expected.end(), b.begin(), b.end());
    expected.insert(expected.end(), c.begin(), c.end());
    tap_tests::require_equal(ring.latest(3), expected, "basic latest span mismatch");
    ring.rewind(2);
    tap_tests::require(ring.size() == 1, "rewind size mismatch");
    tap_tests::require_equal(ring.latest(1), a, "rewind retained the wrong frame");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_basic); }
