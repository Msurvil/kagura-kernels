#include "support.hpp"

int main() {
    using dvr::Status;
    test::Buffers<32, 2, 2> buffers;
    std::array<dvr::UndoEntry, 9> log{};
    constexpr std::array<dvr::ExpertId, 1> one{0};
    constexpr std::array<dvr::ExpertId, 2> two{0, 1};
    constexpr std::array<dvr::ExpertId, 3> three{1, 1, 0};

    {
        dvr::SpecTransactionLedger empty({{}, {}, buffers.window, {}, log}, 1);
        CHECK(empty.begin_round(0) == Status::ok);
        CHECK(empty.append_step(1, {}) == Status::out_of_pages);
        CHECK(empty.log_size() == 0);
        empty.abort_all();
        test::check_state(empty, 1, 0);
    }
    {
        auto storage = buffers.storage(log);
        storage.experts = {};
        dvr::SpecTransactionLedger no_experts(storage, 1);
        CHECK(no_experts.begin_round(0) == Status::ok);
        CHECK(no_experts.append_step(1, one) == Status::invalid_expert);
        CHECK(no_experts.append_step(1, {}) == Status::ok);
        CHECK(no_experts.commit(1) == Status::ok);
        test::check_state(no_experts, 1, 32);
    }
    for (std::size_t capacity = 0; capacity < 4; ++capacity) {
        dvr::SpecTransactionLedger ledger(buffers.storage(std::span{log}.first(capacity)), 1);
        const auto empty = buffers;
        CHECK(ledger.begin_round(1) == Status::ok);
        CHECK(ledger.append_step(5, one) == Status::log_full);
        CHECK(ledger.log_size() == 0);
        CHECK(ledger.step_count() == 0);
        buffers.check_bytes(empty);
        CHECK(ledger.commit(0) == Status::ok);
    }

    dvr::SpecTransactionLedger ledger(buffers.storage(log), 1);
    // Retaining four entries each round visits every starting offset modulo nine.
    for (std::size_t i = 0; i < 27; ++i) {
        const auto original = buffers;
        CHECK(ledger.begin_round(2 * i) == Status::ok);
        CHECK(ledger.append_step(i, one) == Status::ok);
        CHECK(ledger.append_step(i, two) == Status::ok);
        CHECK(ledger.log_size() == log.size());
        CHECK(ledger.append_step(i, {}) == Status::log_full);
        ledger.abort_all();
        buffers.check_bytes(original);
        test::check_idle(ledger);

        CHECK(ledger.begin_round(2 * i + 1) == Status::ok);
        CHECK(ledger.append_step(i + 1, one) == Status::ok);
        const auto prefix = buffers;
        CHECK(ledger.append_step(55, three) == Status::log_full);
        CHECK(ledger.log_size() == 4);
        CHECK(ledger.step_count() == 1);
        buffers.check_bytes(prefix);
        CHECK(ledger.append_step(66, two) == Status::ok);
        CHECK(ledger.log_size() == 9);
        CHECK(ledger.commit(1) == Status::ok);
        buffers.check_bytes(prefix);
        test::check_state(ledger, 1, 32);
    }
}
