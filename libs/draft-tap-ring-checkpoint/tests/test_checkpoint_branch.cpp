#include "test_support.hpp"

namespace tap_tests {
void test_branch() {
    draft_tap::TapRingCheckpoint ring(8, 2, 2);
    const auto a = tap_tests::frame(4, 11);
    const auto b = tap_tests::frame(4, 22);
    const auto c = tap_tests::frame(4, 33);
    const auto x = tap_tests::frame(4, 44);
    ring.push(a); ring.push(b); ring.create_checkpoint(1);
    ring.push(c); ring.create_checkpoint(2);
    ring.restore_checkpoint(1);
    ring.push(x); ring.create_checkpoint(3);
    ring.restore_checkpoint(2);
    std::vector<draft_tap::quantized_word> abc;
    abc.insert(abc.end(), a.begin(), a.end());
    abc.insert(abc.end(), b.begin(), b.end());
    abc.insert(abc.end(), c.begin(), c.end());
    tap_tests::require_equal(ring.latest(3), abc, "branch restore of turn 2 failed");
    ring.restore_checkpoint(3);
    std::vector<draft_tap::quantized_word> abx;
    abx.insert(abx.end(), a.begin(), a.end());
    abx.insert(abx.end(), b.begin(), b.end());
    abx.insert(abx.end(), x.begin(), x.end());
    tap_tests::require_equal(ring.latest(3), abx, "branch restore of turn 3 failed");
    tap_tests::require(ring.checkpoint_delta_frames(3) == 1, "branch delta was not incremental");

    draft_tap::TapRingCheckpoint stress(5, 1, 3);
    std::vector<std::vector<draft_tap::quantized_word>> model;
    auto push_model = [&](std::uint16_t seed) {
        auto value = tap_tests::frame(3, seed);
        stress.push(value);
        model.push_back(value);
        if (model.size() > 5) model.erase(model.begin());
    };
    for (std::uint16_t seed = 1; seed <= 5; ++seed) push_model(seed);
    stress.create_checkpoint(40);
    push_model(6);
    push_model(7);
    stress.rewind(2);
    model.pop_back();
    model.pop_back();
    stress.create_checkpoint(41);
    push_model(8);
    push_model(9);
    push_model(10);
    stress.create_checkpoint(42);
    stress.restore_checkpoint(40);
    std::vector<draft_tap::quantized_word> snapshot40;
    for (const auto& value : std::vector<std::vector<draft_tap::quantized_word>>{
             tap_tests::frame(3, 1), tap_tests::frame(3, 2), tap_tests::frame(3, 3), tap_tests::frame(3, 4), tap_tests::frame(3, 5)}) {
        snapshot40.insert(snapshot40.end(), value.begin(), value.end());
    }
    tap_tests::require_equal(stress.latest(5), snapshot40, "wrapped checkpoint snapshot mismatch");
    stress.restore_checkpoint(41);
    std::vector<draft_tap::quantized_word> snapshot41;
    for (std::uint16_t seed = 3; seed <= 5; ++seed) {
        const auto value = tap_tests::frame(3, seed);
        snapshot41.insert(snapshot41.end(), value.begin(), value.end());
    }
    tap_tests::require_equal(stress.latest(3), snapshot41, "rewound checkpoint snapshot mismatch");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_branch); }
