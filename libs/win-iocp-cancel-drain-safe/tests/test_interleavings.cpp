#include "support.hpp"

#include <thread>

namespace {
using namespace safe_io;

struct Scenario {
    SafeIoSlotTable* table = nullptr;
    test_support::Event issued, resume_issue, delivered, resume_cancel;
    std::atomic<unsigned> callbacks{0};

    static void hook(void* ctx, MockBackend& mock, MockPoint point, Ticket ticket) noexcept {
        auto& s = *static_cast<Scenario*>(ctx);
        if (point == MockPoint::issued) {
            s.issued.signal();
            s.resume_issue.wait();
        } else {
            CHECK(s.table->inspect(ticket.slot)->state == State::Canceling);
            CHECK(mock.complete_one(ticket.slot, MockResult::force_success));
            s.delivered.signal();
            s.resume_cancel.wait();
        }
    }

    static void callback(void* ctx, const Completion& c) noexcept {
        auto& s = *static_cast<Scenario*>(ctx);
        CHECK(c.data.size() == 8 && c.outcome == Outcome::success);
        CHECK(s.table->inspect(0)->state == State::Quarantined);
        CHECK(s.table->try_submit(1, 0, 8) == SubmitResult::full);
        ++s.callbacks;
    }
};

void cancel_during_issue() {
    Scenario s;
    SafeIoSlotTable table(1, 8, std::make_unique<MockBackend>(Scenario::hook, &s),
                          Scenario::callback, &s);
    s.table = &table;
    std::thread issuer([&] { CHECK(table.try_submit(4, 1, 8) == SubmitResult::accepted); });
    s.issued.wait();
    CHECK(table.inspect(0)->state == State::Armed);
    CHECK(table.cancel_generation(4) == 1);
    CHECK(table.inspect(0)->state == State::Canceling);
    CHECK(table.cancel_generation(4) == 0);
    s.resume_issue.signal();
    s.delivered.wait();
    // The callback has returned but cancel still owns the native object.
    CHECK(s.callbacks == 1 && table.inflight() == 1);
    CHECK(table.try_submit(4, 20, 1) == SubmitResult::full);
    s.resume_cancel.signal();
    issuer.join();
    test_support::expect_clean(table, 1);
}

void packet_inside_issue() {
    Scenario s;
    auto owned = std::make_unique<MockBackend>(Scenario::hook, &s);
    auto& mock = *owned;
    SafeIoSlotTable table(1, 8, std::move(owned), Scenario::callback, &s);
    s.table = &table;
    std::thread issuer([&] { CHECK(table.try_submit(4, 0, 8) == SubmitResult::accepted); });
    s.issued.wait();
    CHECK(mock.complete_one(0));
    CHECK(table.cancel_generation(4) == 0);
    CHECK(table.try_submit(4, 0, 8) == SubmitResult::full);
    CHECK(table.inflight() == 1);
    s.resume_issue.signal();
    issuer.join();
    test_support::expect_clean(table, 1);
}

void callback_outlives_cancel() {
    Scenario s;
    const auto hook = [](void* ctx, MockBackend&, MockPoint point, Ticket) noexcept {
        auto& scenario = *static_cast<Scenario*>(ctx);
        if (point == MockPoint::cancel_requested) {
            scenario.issued.signal();
            scenario.resume_cancel.wait();
        }
    };
    const auto callback = [](void* ctx, const Completion& c) noexcept {
        auto& scenario = *static_cast<Scenario*>(ctx);
        CHECK(c.outcome == Outcome::aborted);
        scenario.delivered.signal();
        scenario.resume_issue.wait();
    };
    auto owned = std::make_unique<MockBackend>(hook, &s);
    auto& mock = *owned;
    SafeIoSlotTable table(1, 8, std::move(owned), callback, &s);
    CHECK(table.try_submit(9, 0, 8) == SubmitResult::accepted);
    std::thread cancel([&] { CHECK(table.cancel_generation(9) == 1); });
    s.issued.wait();
    std::thread packet([&] { CHECK(mock.complete_one(0)); });
    s.delivered.wait();
    s.resume_cancel.signal();
    cancel.join();
    CHECK(table.inflight() == 1);
    CHECK(table.try_submit(9, 0, 1) == SubmitResult::full);
    s.resume_issue.signal();
    packet.join();
    test_support::expect_clean(table, 1);
}

} // namespace

int main() {
    ::cancel_during_issue();
    ::packet_inside_issue();
    ::callback_outlives_cancel();
}
