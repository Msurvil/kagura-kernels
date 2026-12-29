#include "support.hpp"

#include <array>

int main() {
    using namespace safe_io;
    struct Record {
        std::array<std::size_t, 3> calls{};
        const std::byte* first_buffer = nullptr;
    } record;
    const auto on_read = [](void* context, const Completion& c) noexcept {
        auto& r = *static_cast<Record*>(context);
        ++r.calls[c.ticket.slot];
        if (c.outcome == Outcome::aborted) {
            CHECK(c.data.empty());
        } else {
            CHECK(c.outcome == Outcome::success);
            CHECK(c.data.size() == 16);
            CHECK(c.data.front() == static_cast<std::byte>(c.offset & 255));
            if (c.ticket.slot == 0) {
                if (r.first_buffer) {
                    CHECK(r.first_buffer == c.data.data());
                }
                r.first_buffer = c.data.data();
            }
        }
    };

    auto owned = std::make_unique<MockBackend>();
    auto& mock = *owned;
    SafeIoSlotTable table(3, 16, std::move(owned), on_read, &record);
    CHECK(table.try_submit(0, 12, 16) == SubmitResult::accepted);
    CHECK(table.try_submit(UINT32_MAX, 30, 16) == SubmitResult::accepted);
    CHECK(table.try_submit(0, 24, 16) == SubmitResult::accepted);
    const auto original = table.inspect(0)->ticket;
    CHECK(table.cancel_generation(1) == 0);
    CHECK(table.cancel_generation(0) == 2);
    CHECK(table.cancel_generation(0) == 0);
    CHECK(table.inflight() == 3);
    CHECK(table.inspect(0)->state == State::Quarantined);
    CHECK(table.inspect(1)->state == State::InFlight);
    CHECK(table.inspect(2)->state == State::Quarantined);
    CHECK(table.try_submit(7, 0, 16) == SubmitResult::full);

    CHECK(mock.complete_one(0, MockResult::force_success));
    CHECK(table.try_submit(0, 17, 16) == SubmitResult::accepted);
    CHECK(table.inspect(0)->ticket.sequence != original.sequence);
    CHECK(mock.complete_one(2));
    CHECK(!mock.complete_one(2));
    CHECK(mock.complete_one(0));
    CHECK(table.cancel_generation(UINT32_MAX) == 1);
    table.drain_all_before_destroy();
    table.drain_all_before_destroy();
    CHECK(table.try_submit(0, 0, 1) == SubmitResult::closed);
    CHECK(table.cancel_generation(0) == 0);
    test_support::expect_clean(table, 4);
    CHECK(record.calls[0] == 2 && record.calls[1] == 1 && record.calls[2] == 1);
    CHECK(table.statistics().succeeded == 2);
    CHECK(table.statistics().aborted == 2);
}
