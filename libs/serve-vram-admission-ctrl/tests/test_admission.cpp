#include "check.hpp"

using namespace admission;

int main() {
    auto config = test::config();
    config.max_concurrency = 2;
    config.max_queue_depth = 2;
    Controller ctrl(config);
    const auto a = ctrl.try_admit({Priority::Interactive, 30, 50}, 0);
    CHECK(a.outcome == Outcome::Admitted && a.wait_ms == 0);
    const auto b = ctrl.try_admit({Priority::Background, 10, 11}, 0);
    CHECK(b.outcome == Outcome::Queued && b.wait_ms == config.service_time_ms);
    CHECK(!ctrl.grow(b.ticket, 1, 0));
    CHECK(!ctrl.shrink(b.ticket, 1, 0));
    const auto c = ctrl.try_admit({Priority::Interactive, 20}, 0);
    CHECK(c.outcome == Outcome::Admitted);
    auto stats = ctrl.snapshot();
    CHECK(stats.active_reqs == 2 && stats.active_pages == 50);
    CHECK(stats.reserved_output_pages == 50 && stats.peak_kv_pages == 100);
    CHECK(ctrl.grow(a.ticket, 50, 1));
    CHECK(!ctrl.grow(a.ticket, 1, 1));
    CHECK(ctrl.inspect(a.ticket).pages == 80);
    CHECK(ctrl.snapshot().reserved_output_pages == 0);
    const auto d = ctrl.try_admit({Priority::Batch, 1}, 1);
    CHECK(d.outcome == Outcome::Queued);
    const auto e = ctrl.try_admit({Priority::Batch, 1}, 1);
    CHECK(e.outcome == Outcome::RejectedRetryAfter && e.wait_ms == 40);
    CHECK(e.ticket == Ticket{});
    CHECK(ctrl.release(d.ticket, 2));
    CHECK(!ctrl.release(d.ticket, 2));
    CHECK(ctrl.release(c.ticket, 2));
    CHECK(ctrl.inspect(b.ticket).state == State::Queued);
    CHECK(!ctrl.shrink(a.ticket, 81, 3));
    CHECK(ctrl.shrink(a.ticket, 1, 3));
    CHECK(ctrl.inspect(b.ticket).state == State::Active);
    CHECK(ctrl.release(a.ticket, 3));
    const auto f = ctrl.try_admit({Priority::Batch, 1}, 3);
    CHECK(f.outcome == Outcome::Admitted && f.ticket.slot == a.ticket.slot);
    CHECK(f.ticket != a.ticket);
    CHECK(!ctrl.grow(a.ticket, 2, 3) && !ctrl.release(a.ticket, 3));
    CHECK(ctrl.inspect(a.ticket).state == State::Gone);
    CHECK(ctrl.release(f.ticket, 3) && ctrl.release(b.ticket, 3));
    stats = ctrl.snapshot();
    CHECK(stats.active_pages == 0 && stats.reserved_output_pages == 0);
    CHECK(stats.queued == 0 && stats.paused == 0 && stats.active_reqs == 0);
    CHECK(stats.admitted == 4 && stats.rejected == 1 && stats.peak_queue_depth == 2);

    Controller automatic;
    const auto live = automatic.try_admit({Priority::Interactive, 1});
    automatic.tick();
    CHECK(automatic.release(live.ticket));
    return 0;
}
