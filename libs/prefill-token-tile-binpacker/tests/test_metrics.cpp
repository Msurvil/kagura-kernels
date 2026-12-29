#include "test_support.hpp"

int main() {
    constexpr std::array counts{1u, 3u, 4u, 0u, 6u, 64u, 65u};
    const auto fixed = test::pack(counts, {2, 4, prefill::Policy::Fixed64}).result;
    CHECK(fixed.useful_tokens == 143);
    CHECK(fixed.padded_tokens == 264);
    CHECK(fixed.padding_waste() == 121.0 / 264.0);
    CHECK(fixed.launch_count() == 2);
    CHECK(fixed.wave_count == 4);
    CHECK(fixed.thread_group_utilization() == 7.0 / 8.0);
    CHECK(fixed.makespan == 133);

    const auto adaptive = test::pack(counts, {2, 4}).result;
    CHECK(adaptive.useful_tokens == 143);
    CHECK(adaptive.padded_tokens == 168);
    CHECK(adaptive.padding_waste() == 25.0 / 168.0);
    CHECK(adaptive.launch_count() == 3);
    CHECK(adaptive.wave_count == 4);
    CHECK(adaptive.thread_group_utilization() == 7.0 / 8.0);
    CHECK(adaptive.makespan == 85);

    const auto underfilled = test::pack(std::array{16u, 16u, 1u}, {5, 1}).result;
    CHECK(underfilled.padding_waste() == 0.0);
    CHECK(underfilled.wave_count == 2);
    CHECK(underfilled.thread_group_utilization() == 3.0 / 10.0);
    CHECK(underfilled.makespan == 17);
}
