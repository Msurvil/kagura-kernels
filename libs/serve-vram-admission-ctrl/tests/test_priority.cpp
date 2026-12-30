#include "check.hpp"

using namespace admission;

int main() {
    auto c = test::config();
    c.max_concurrency = 1;
    Controller ctrl(c);
    const Request fast{Priority::Interactive, 1};
    const auto blocker = ctrl.try_admit(fast, 0);
    const auto idle = ctrl.try_admit({Priority::Background, 1}, 1);
    const auto batch = ctrl.try_admit({Priority::Batch, 1}, 2);
    const auto first = ctrl.try_admit(fast, 3);
    const auto second = ctrl.try_admit(fast, 3);
    CHECK(ctrl.release(blocker.ticket, 4));
    CHECK(ctrl.inspect(first.ticket).state == State::Active);
    CHECK(ctrl.release(first.ticket, 5));
    CHECK(ctrl.inspect(second.ticket).state == State::Active);
    CHECK(ctrl.release(second.ticket, 6));
    CHECK(ctrl.inspect(batch.ticket).state == State::Active);
    CHECK(ctrl.release(batch.ticket, 7));
    CHECK(ctrl.inspect(idle.ticket).state == State::Active);
    CHECK(ctrl.release(idle.ticket, 7));

    // Constant Interactive arrivals. Batch and Background reach the highest
    // rank exactly one and two aging intervals after joining.
    auto running = ctrl.try_admit(fast, 10);
    const auto slow = ctrl.try_admit({Priority::Background, 1}, 10);
    const auto normal = ctrl.try_admit({Priority::Batch, 1}, 10);
    for (Millis t = 11; t <= 30; ++t) {
        const auto next = ctrl.try_admit(fast, t);
        CHECK(next.outcome == Outcome::Queued);
        CHECK(ctrl.release(running.ticket, t));
        if (t == 20 || t == 30) {
            const auto promoted = t == 20 ? normal : slow;
            CHECK(ctrl.inspect(promoted.ticket).state == State::Active);
            CHECK(ctrl.release(promoted.ticket, t));
        }
        CHECK(ctrl.inspect(next.ticket).state == State::Active);
        running = next;
    }

    // Do not let cheap newcomers consume credit or memory needed by an aged head.
    c.max_concurrency = 3;
    c.burst_tokens = 3;
    c.tokens_per_second = 100;
    Controller drain(c);
    const auto hold = drain.try_admit({Priority::Interactive, 90, 0, 3}, 0);
    const auto large = drain.try_admit({Priority::Background, 100, 0, 3}, 0);
    const auto cheap = drain.try_admit(fast, 20);
    CHECK(cheap.outcome == Outcome::Queued);
    CHECK(drain.release(hold.ticket, 20));
    drain.tick(29);
    CHECK(drain.snapshot().active_reqs == 0);
    drain.tick(30);
    CHECK(drain.inspect(large.ticket).state == State::Active);
    CHECK(drain.inspect(cheap.ticket).state == State::Queued);
    return 0;
}
