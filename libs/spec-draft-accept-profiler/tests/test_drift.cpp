#include "spec_draft/profiler.hpp"
#include "check.hpp"

using namespace spec_draft;

int main() {
    RoundProfiler p({100, 4, 0.5});
    const auto push = [&](std::size_t n, std::size_t accepted) {
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(p.ingest({1, accepted, 2, 20, 0, 0, accepted ? "prose" : "code"}) == Status::ok);
        }
    };
    const auto& d = p.drift();
    push(7, 1);
    CHECK(!d.ready);
    push(1, 1);
    CHECK(d.ready && d.direction == Direction::steady);
    push(1, 0);
    CHECK(d.delta == -0.25 && d.falls == 0);
    push(1, 0);
    CHECK(d.direction == Direction::fall && d.falls == 1 && d.last_change_round == 10);
    push(2, 0);
    CHECK(d.delta == -1 && d.previous_alpha == 1 && d.recent_alpha == 0);
    CHECK(d.falls == 1);
    push(4, 0);
    CHECK(d.direction == Direction::steady && d.delta == 0);
    push(4, 1);
    CHECK(d.direction == Direction::rise && d.delta == 1);
    CHECK(d.rises == 1 && d.last_change_round == 18);
    push(32, 1);
    CHECK(d.rises == 1 && d.falls == 1 && d.delta == 0);

    RoundProfiler one({100, 1, 1.0});
    CHECK(one.ingest({3, 3, 0, 0}) == Status::ok);
    CHECK(one.ingest({4, 0, 0, 0}) == Status::ok);
    CHECK(one.drift().direction == Direction::fall);
    CHECK(one.ingest({1, 1, 0, 0}) == Status::ok);
    CHECK(one.drift().direction == Direction::rise);
    CHECK(one.ingest({0, 0, 0, 0}) == Status::ok);
    CHECK(!one.drift().ready && one.drift().direction == Direction::steady);

    RoundProfiler threshold({20, 10, 0.2});
    for (int i = 0; i < 20; ++i) {
        CHECK(threshold.ingest({1, static_cast<std::size_t>(i < 5 || (i >= 10 && i < 17)), 0, 0})
              == Status::ok);
    }
    CHECK(threshold.drift().delta == 0.2);
    CHECK(threshold.drift().direction == Direction::rise);
}
