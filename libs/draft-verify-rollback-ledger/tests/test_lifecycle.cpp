#include "support.hpp"

int main() {
    using dvr::Status;
    test::Buffers<4, 3, 2> buffers;
    std::array<dvr::UndoEntry, 16> log{};
    constexpr std::array<dvr::ExpertId, 2> route{1, 0};
    auto storage = buffers.storage(log);
    {
        dvr::SpecTransactionLedger invalid(storage, 0);
        CHECK(invalid.begin_round(0) == Status::invalid_storage);
    }
    {
        auto invalid = storage;
        invalid.draft_window = {};
        dvr::SpecTransactionLedger ledger(invalid, 1);
        CHECK(ledger.begin_round(0) == Status::invalid_storage);
    }
    {
        auto invalid = storage;
        invalid.free_pages = invalid.free_pages.first(3);
        dvr::SpecTransactionLedger ledger(invalid, 1);
        CHECK(ledger.begin_round(0) == Status::invalid_storage);
    }

    auto committed = buffers;
    {
        dvr::SpecTransactionLedger ledger(storage, 2);
        CHECK(ledger.append_step(10, route) == Status::no_active_round);
        CHECK(ledger.commit(0) == Status::no_active_round);
        ledger.abort_all();
        CHECK(ledger.begin_round(0) == Status::ok);
        CHECK(ledger.commit(0) == Status::ok);
        CHECK(ledger.commit(0) == Status::ok);
        test::check_idle(ledger);

        CHECK(ledger.begin_round(42) == Status::ok);
        CHECK(ledger.append_step(10, route) == Status::ok);
        const auto tentative = buffers;
        CHECK(ledger.begin_round(77) == Status::round_active);
        CHECK(ledger.active_round() == 42);
        CHECK(ledger.commit((std::numeric_limits<std::size_t>::max)()) ==
              Status::invalid_accepted_count);
        CHECK(ledger.step_count() == 1);
        CHECK(ledger.log_size() == 5);
        buffers.check_bytes(tentative);
        CHECK(ledger.commit(1) == Status::ok);
        CHECK(ledger.commit(1) == Status::ok);
        CHECK(ledger.commit(0) == Status::no_active_round);
        ledger.abort_all();
        test::check_idle(ledger);
        buffers.check_bytes(tentative);
        committed = buffers;

        CHECK(ledger.begin_round(43) == Status::ok);
        CHECK(ledger.append_step(11, route) == Status::ok);
        CHECK(ledger.append_step(12, route) == Status::ok);
        ledger.abort_all();
        ledger.abort_all();
        CHECK(ledger.commit(1) == Status::no_active_round);
        buffers.check_bytes(committed);
        test::check_state(ledger, 2, 4);
        CHECK(ledger.begin_round(44) == Status::ok);
        CHECK(ledger.append_step(13, route) == Status::ok);
        CHECK(ledger.append_step(14, route) == Status::ok);
    }
    // Abandoning a round also rolls it back.
    buffers.check_bytes(committed);
}
