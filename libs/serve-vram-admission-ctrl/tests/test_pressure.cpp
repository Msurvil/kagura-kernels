#include "check.hpp"

#include <array>

using namespace admission;

namespace test {

struct Moves {
    std::array<Ticket, 8> out{};
    std::array<Ticket, 8> in{};
    std::size_t outs = 0;
    std::size_t ins = 0;
};

void swap_out(void* arg, Ticket t, View v) noexcept {
    auto& log = *static_cast<Moves*>(arg);
    CHECK(v.state == State::Active && v.priority == Priority::Batch);
    log.out.at(log.outs++) = t;
}

void swap_in(void* arg, Ticket t, View v) noexcept {
    auto& log = *static_cast<Moves*>(arg);
    CHECK(v.state == State::Active && v.priority == Priority::Batch);
    log.in.at(log.ins++) = t;
}

void hysteresis() {
    test::Moves moves;
    Controller ctrl(test::config(), {&moves, test::swap_out, test::swap_in});
    const auto fast = ctrl.try_admit({Priority::Interactive, 40, 17}, 0);
    const auto older = ctrl.try_admit({Priority::Batch, 10}, 0);
    const auto victim = ctrl.try_admit({Priority::Batch, 20, 10}, 0);
    CHECK(ctrl.grow(fast.ticket, 10, 1));
    CHECK(ctrl.snapshot().active_pages == 80 && moves.outs == 0);
    CHECK(ctrl.grow(fast.ticket, 1, 2));
    const auto stats = ctrl.snapshot();
    CHECK(stats.active_pages == 61 && stats.reserved_output_pages == 6);
    CHECK(stats.active_reqs == 2 && stats.paused == 1 && stats.peak_kv_pages == 97);
    CHECK(moves.outs == 1 && moves.out[0] == victim.ticket);
    CHECK(ctrl.inspect(older.ticket).state == State::Active);
    CHECK(ctrl.inspect(victim.ticket).state == State::Paused);
    CHECK(ctrl.inspect(victim.ticket).reserved_output_pages == 10);
    CHECK(!ctrl.grow(victim.ticket, 1, 3) && !ctrl.shrink(victim.ticket, 1, 3));
    CHECK(ctrl.shrink(fast.ticket, 11, 3));
    CHECK(ctrl.snapshot().active_pages == 50 && moves.ins == 0);
    const auto before = ctrl.snapshot().available_millitokens;
    CHECK(ctrl.shrink(fast.ticket, 1, 3));
    CHECK(moves.ins == 1 && moves.in[0] == victim.ticket);
    CHECK(ctrl.snapshot().active_pages == 69 && ctrl.snapshot().reserved_output_pages == 16);
    CHECK(ctrl.snapshot().available_millitokens == before);
    CHECK(ctrl.snapshot().resumptions == 1 && ctrl.snapshot().preemptions == 1);
}

void atomic_growth() {
    Controller ctrl(test::config());
    const auto fast = ctrl.try_admit({Priority::Interactive, 30}, 0);
    const auto fixed = ctrl.try_admit({Priority::Background, 20, 5}, 0);
    const auto a = ctrl.try_admit({Priority::Batch, 15, 5}, 0);
    const auto b = ctrl.try_admit({Priority::Batch, 10, 10}, 0);
    CHECK(!ctrl.grow(fast.ticket, 46, 1)); // Even both victims would be insufficient.
    CHECK(ctrl.snapshot().preemptions == 0 && ctrl.snapshot().active_pages == 75);
    CHECK(ctrl.grow(fast.ticket, 45, 1));
    CHECK(ctrl.snapshot().paused == 2 && ctrl.snapshot().peak_kv_pages == 100);
    CHECK(ctrl.inspect(fixed.ticket).state == State::Active);
    CHECK(ctrl.release(b.ticket, 2)); // Cancel a paused request.
    CHECK(ctrl.release(fast.ticket, 3));
    CHECK(ctrl.inspect(a.ticket).state == State::Active);
    CHECK(ctrl.snapshot().paused == 0 && ctrl.snapshot().resumptions == 1);
    CHECK(ctrl.snapshot().active_pages == 35 && ctrl.snapshot().reserved_output_pages == 10);
}

void recovery_under_load() {
    auto c = test::config();
    c.max_concurrency = 2;
    Controller ctrl(c);
    const auto run = ctrl.try_admit({Priority::Batch, 55}, 0);
    const auto victim = ctrl.try_admit({Priority::Batch, 25}, 0);
    CHECK(ctrl.grow(run.ticket, 1, 1));
    CHECK(ctrl.inspect(run.ticket).state == State::Active);
    const auto backfill = ctrl.try_admit({Priority::Interactive, 10}, 2);
    CHECK(backfill.outcome == Outcome::Admitted);
    CHECK(ctrl.release(backfill.ticket, 11));
    const auto queued = ctrl.try_admit({Priority::Interactive, 10}, 11);
    CHECK(queued.outcome == Outcome::Queued);
    CHECK(ctrl.release(run.ticket, 12));
    CHECK(ctrl.inspect(victim.ticket).state == State::Active);
    CHECK(ctrl.inspect(queued.ticket).state == State::Active);
    CHECK(ctrl.grow(queued.ticket, 50, 13));
    CHECK(ctrl.snapshot().preemptions == 1); // The aged resume is protected.
    CHECK(ctrl.snapshot().active_pages == 85);
}

void restore_limits() {
    Controller ctrl(test::config());
    const auto run = ctrl.try_admit({Priority::Interactive, 30}, 0);
    const auto batch = ctrl.try_admit({Priority::Batch, 20, 50}, 0);
    // Unreserved growth needs space even though resident pages are below high.
    CHECK(ctrl.grow(run.ticket, 1, 1));
    CHECK(ctrl.snapshot().active_pages == 31 && ctrl.snapshot().paused == 1);
    ctrl.tick(50);
    CHECK(ctrl.inspect(batch.ticket).state == State::Paused);
    CHECK(ctrl.shrink(run.ticket, 1, 51));
    CHECK(ctrl.inspect(batch.ticket).state == State::Active);
    CHECK(ctrl.snapshot().reserved_output_pages == 50 && ctrl.snapshot().peak_kv_pages == 100);

    Controller other(test::config());
    const auto a = other.try_admit({Priority::Interactive, 40}, 0);
    const auto b = other.try_admit({Priority::Batch, 35, 10}, 0);
    CHECK(other.grow(a.ticket, 6, 1));
    CHECK(other.snapshot().active_pages == 46);
    CHECK(other.inspect(b.ticket).state == State::Paused); // Restoring would cross high again.
    CHECK(other.shrink(a.ticket, 1, 2));
    CHECK(other.inspect(b.ticket).state == State::Active);
    CHECK(other.snapshot().active_pages == 80);
}

} // namespace test

int main() {
    test::hysteresis();
    test::atomic_growth();
    test::recovery_under_load();
    test::restore_limits();
    return 0;
}
