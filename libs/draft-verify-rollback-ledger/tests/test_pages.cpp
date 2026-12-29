#include "support.hpp"

int main() {
    using dvr::Status;
    test::Buffers<3, 2, 1> buffers;
    std::array<dvr::UndoEntry, 32> log{};
    constexpr std::array<dvr::ExpertId, 1> route{0};
    dvr::SpecTransactionLedger ledger(buffers.storage(log), 3);

    CHECK(ledger.begin_round(10) == Status::ok);
    for (std::size_t i = 0; i < 9; ++i) {
        CHECK(ledger.append_step(10 + i, route) == Status::ok);
        test::check_state(ledger, 3, 3);
    }
    CHECK(ledger.state().target.free_pages.empty());
    const auto full = buffers;
    CHECK(ledger.append_step(20, route) == Status::out_of_pages);
    CHECK(ledger.step_count() == 9);
    CHECK(ledger.log_size() == 30);
    buffers.check_bytes(full);
    CHECK(ledger.commit(4) == Status::ok);
    test::check_state(ledger, 3, 3);
    CHECK(buffers.table[2] == dvr::no_page);
    CHECK(buffers.free[0] == 0);
    const auto before = buffers;

    // Tokens five and six share the retained second page. Only seven needs a new one.
    for (std::uint64_t round = 11; round <= 110; ++round) {
        CHECK(ledger.begin_round(round) == Status::ok);
        CHECK(ledger.append_step(5, route) == Status::ok);
        CHECK(ledger.append_step(6, route) == Status::ok);
        CHECK(ledger.state().target.pages.size() == 2);
        CHECK(ledger.append_step(7, route) == Status::ok);
        CHECK(ledger.state().target.pages[2] == 0);
        ledger.abort_all();
        buffers.check_bytes(before);
        test::check_state(ledger, 3, 3);
    }
}
