#include "checks.hpp"

#include <limits>

int main() {
    ps::Workspace none(0);
    const ps::Layer empty({});
    ::test::partition(empty, empty.greedy());
    ::test::partition(empty, empty.threshold(256));
    ::test::partition(empty, empty.optimal(none));
    CHECK(empty.optimal(none).timing.makespan_ticks == 0);
    CHECK(none.peak_states() == 0);

    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    std::array<ps::Expert, ps::max_experts> experts{};
    for (std::uint32_t i = 0; i < experts.size(); ++i) {
        experts[i] = {limit - i, i + 1, limit};
    }
    const ps::Hardware hw{4, 1, 2, 2, 1, 1, 2, 1};
    const ps::Layer full(experts, hw);
    const auto total = ps::Ticks{limit} * ps::max_experts;
    CHECK(full.status() == ps::Status::ok);
    CHECK(full.threshold(limit).timing.cpu_ticks == total);
    CHECK(full.threshold(0).timing.gpu_ticks == total);
    CHECK(full.optimal(none).status == ps::Status::workspace_exhausted);

    ps::Workspace tight(128);
    const auto failed = full.optimal(tight);
    CHECK(failed.status == ps::Status::workspace_exhausted);
    CHECK(failed.cpu_set().empty() && failed.gpu_set().empty());
    CHECK(tight.peak_states() == tight.capacity());
    const ps::Layer single(std::span{experts}.first(1), hw);
    ::test::partition(single, single.optimal(tight));
    CHECK(tight.peak_states() == 2);

    ps::Workspace enough(129);
    const auto optimal = full.optimal(enough);
    ::test::partition(full, optimal);
    ::test::same_plan(optimal, full.greedy());
    CHECK(optimal.timing.makespan_ticks == total / 2);
    CHECK(enough.peak_states() == enough.capacity());
    CHECK(optimal.cpu_count == 128);
    CHECK(optimal.gpu_set().back() == limit);

    ++experts[0].weight_bytes;
    CHECK(ps::Layer(experts, hw).status() == ps::Status::cost_overflow);
}
