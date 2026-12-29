#include "check.hpp"

using namespace test;

int main() {
    constexpr auto source = pattern<256>();
    Mock mock({4, 64}, source);
    auto& io = mock.io;
    Ticket held, won, posted, queued, next;
    CHECK(io.submit({0, 0, 0, 64}, &held) == Submit::accepted);
    CHECK(io.submit({1, 0, 64, 64}, &won) == Submit::accepted);
    CHECK(io.submit({2, 0, 128, 64}, &posted) == Submit::accepted);
    mock.dispatch();
    CHECK(mock.post(posted));
    CHECK(io.submit({3, 0, 192, 64}, &queued) == Submit::accepted);
    CHECK(io.advance_generation(1));
    mock.dispatch();
    auto s = io.statistics();
    CHECK(s.available == 1 && s.quarantined == 3);
    CHECK(s.cancel_attempts == 3 && s.cancel_not_found == 1 && !s.cancel_errors);
    CHECK(s.canceled_before_start == 1 && s.wasted_bytes_saved == 64);
    CHECK(!mock.post(queued));
    CHECK(io.submit({4, 1, 0, 64}, &next) == Submit::accepted);
    CHECK(next.index == queued.index && next != queued);
    CHECK(io.submit({4, 1, 0, 64}) == Submit::full);
    mock.dispatch();
    CHECK(!mock.post(queued));
    CHECK(mock.post(won, Mock::Outcome::success));
    CHECK(!mock.post(won));
    CHECK(mock.drain() == 2);
    CHECK(io.statistics().quarantined == 1);
    CHECK(mock.post(next));
    CHECK(mock.drain() == 1);
    Completion out;
    std::array<std::byte, 64> data{};
    CHECK(io.try_receive(data, out) == Receive::ready && out.ticket == next);

    // Never post the oldest completion during the advance loop. Any tail
    // dependency would deadlock here. Other slots must remain reusable.
    for (std::uint64_t gen = 2; gen <= 10001; ++gen) {
        CHECK(io.advance_generation(gen));
        CHECK(io.submit({0, gen, 0, 1}, &next) == Submit::accepted);
        CHECK(next.index != held.index);
        mock.dispatch();
        CHECK(mock.post(next) && mock.drain() == 1);
        CHECK(io.try_receive(data, out) == Receive::ready && out.ticket == next);
    }
    CHECK(!mock.post(held, Mock::Outcome::aborted, 65));
    CHECK(mock.post(held, Mock::Outcome::automatic, 13));
    CHECK(io.statistics().quarantined == 1);
    CHECK(mock.drain() == 1);
    CHECK(!mock.post(held) && mock.drain() == 0);
    CHECK(io.try_receive(data, out) == Receive::empty);
    s = io.statistics();
    CHECK(s.available == 4 && s.canceled_in_flight == 1);
    CHECK(s.wasted_bytes_saved == 64 + 51 && s.late_completions_discarded == 2);
    CHECK(s.completed_useful == 10001 && s.cancel_attempts == 3);
    balanced(s, 4);
}
