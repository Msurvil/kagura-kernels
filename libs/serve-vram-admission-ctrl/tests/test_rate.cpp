#include "check.hpp"

using namespace admission;

int main() {
    auto c = test::config();
    c.burst_tokens = 3;
    c.tokens_per_second = 3;
    c.max_queue_depth = 2;
    Controller ctrl(c);
    const Request one{Priority::Interactive, 1};
    const auto a = ctrl.try_admit({Priority::Interactive, 1, 0, 3}, 100);
    CHECK(a.outcome == Outcome::Admitted);
    CHECK(ctrl.release(a.ticket, 100));
    const auto b = ctrl.try_admit(one, 100);
    CHECK(b.outcome == Outcome::Queued && b.wait_ms == 334);
    const auto d = ctrl.try_admit({Priority::Interactive, 1, 0, 2}, 100);
    CHECK(d.outcome == Outcome::Queued && d.wait_ms == 1000);
    const auto reject = ctrl.try_admit(one, 100);
    CHECK(reject.outcome == Outcome::RejectedRetryAfter && reject.wait_ms == 1334);
    for (Millis t = 101; t <= 433; ++t) {
        ctrl.tick(t);
    }
    CHECK(ctrl.snapshot().available_millitokens == 999);
    ctrl.tick(0);
    CHECK(ctrl.inspect(b.ticket).state == State::Queued);
    ctrl.tick(434);
    CHECK(ctrl.inspect(b.ticket).state == State::Active);
    CHECK(ctrl.snapshot().available_millitokens == 2);
    ctrl.tick(1099);
    CHECK(ctrl.inspect(d.ticket).state == State::Queued);
    ctrl.tick(1100);
    CHECK(ctrl.inspect(d.ticket).state == State::Active);
    CHECK(ctrl.snapshot().available_millitokens == 0);
    ctrl.tick(UINT64_MAX);
    CHECK(ctrl.snapshot().available_millitokens == 3000);
    CHECK(ctrl.try_admit(one, 2000).outcome == Outcome::Admitted);
    ctrl.tick(UINT64_MAX);
    CHECK(ctrl.snapshot().available_millitokens == 2000);

    c.max_queue_depth = 0;
    Controller direct(c);
    CHECK(direct.try_admit({Priority::Batch, 1, 0, 3}, 0).outcome == Outcome::Admitted);
    const auto late = direct.try_admit(one, 333);
    CHECK(late.outcome == Outcome::RejectedRetryAfter && late.wait_ms == 1);
    CHECK(direct.try_admit(one, 334).outcome == Outcome::Admitted);
    return 0;
}
