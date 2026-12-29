#include "support.hpp"

int main() {
    using dvr::Status;
    constexpr std::size_t steps = 13;
    constexpr std::array<dvr::ExpertId, 4> route{2, 0, 1, 2};
    for (std::size_t keep = 0; keep <= steps; ++keep) {
        test::Buffers<8, 4, 3> buffers;
        std::array<dvr::UndoEntry, 64> log{};
        dvr::SpecTransactionLedger ledger(buffers.storage(log), 3);
        CHECK(ledger.begin_round(1) == Status::ok);
        for (std::size_t i = 0; i < 5; ++i) {
            CHECK(ledger.append_step(i + 1, route) == Status::ok);
        }
        CHECK(ledger.commit(5) == Status::ok);

        CHECK(ledger.begin_round(2) == Status::ok);
        auto expected = buffers;
        auto touches = ledger.state().cache.touch_count;
        for (std::size_t i = 0; i < steps; ++i) {
            const auto ids = std::span{route}.first(i % (route.size() + 1));
            CHECK(ledger.append_step(100 + i, ids) == Status::ok);
            if (i + 1 == keep) {
                expected = buffers;
                touches = ledger.state().cache.touch_count;
            }
        }
        CHECK(ledger.commit(keep) == Status::ok);
        test::check_idle(ledger);
        test::check_state(ledger, 3, 8);
        CHECK(ledger.state().target.seq_len == 5 + keep);
        CHECK(ledger.state().cache.touch_count == touches);
        buffers.check_bytes(expected);
        CHECK(ledger.commit(keep) == Status::ok);
        buffers.check_bytes(expected);
    }
}
