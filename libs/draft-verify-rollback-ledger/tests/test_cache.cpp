#include "support.hpp"

int main() {
    using dvr::Status;
    test::Buffers<8, 3, 4> buffers;
    std::array<dvr::UndoEntry, 48> log{};
    dvr::SpecTransactionLedger ledger(buffers.storage(log), 2);
    constexpr std::array<dvr::ExpertId, 3> first{3, 2, 3};
    constexpr std::array<dvr::ExpertId, 2> second{1, 2};
    constexpr std::array<dvr::ExpertId, 5> rejected{3, 0, 0, 0, 1};
    constexpr std::array<dvr::ExpertId, 3> invalid{1, 1, 4};
    CHECK(ledger.begin_round(1) == Status::ok);
    CHECK(ledger.append_step(1, first) == Status::ok);
    CHECK(ledger.append_step(2, second) == Status::ok);
    const auto before = buffers;
    CHECK(ledger.append_step(3, invalid) == Status::invalid_expert);
    CHECK(ledger.log_size() == 10);
    CHECK(ledger.step_count() == 2);
    buffers.check_bytes(before);
    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(ledger.append_step(3 + i, rejected) == Status::ok);
    }
    CHECK(ledger.state().cache.experts[0].frequency == 15);
    CHECK(ledger.commit(2) == Status::ok);
    buffers.check_bytes(before);
    const auto cache = ledger.state().cache;
    CHECK(cache.touch_count == 5);
    CHECK(cache.experts[0] == dvr::ExpertStats{});
    CHECK((cache.experts[1] == dvr::ExpertStats{1, 4}));
    CHECK((cache.experts[2] == dvr::ExpertStats{2, 5}));
    CHECK((cache.experts[3] == dvr::ExpertStats{2, 3}));
    CHECK(ledger.begin_round(2) == Status::ok);
    CHECK(ledger.append_step(3, {}) == Status::ok);
    CHECK(ledger.append_step(4, first) == Status::ok);
    CHECK(ledger.commit(2) == Status::ok);
    CHECK((ledger.state().cache.experts[3] == dvr::ExpertStats{4, 8}));
    CHECK((ledger.state().cache.experts[2] == dvr::ExpertStats{3, 7}));
    test::check_state(ledger, 2, 8);
}
