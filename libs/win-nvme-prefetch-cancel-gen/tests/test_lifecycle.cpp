#include "check.hpp"

#include <algorithm>

using namespace test;

int main() {
    constexpr auto source = pattern<80>();
    Mock mock({2, 32, 7}, source);
    auto& io = mock.io;
    Completion out;
    std::array<std::byte, 32> buffer{};
    CHECK(io.generation() == 7);
    CHECK(io.try_receive(buffer, out) == Receive::empty);
    Ticket first, second;
    const Request request{21, 7, 11, 29};
    CHECK(io.submit(request, &first) == Submit::accepted);
    CHECK(!mock.post(first));
    CHECK(io.submit({22, 7, 75, 16}, &second) == Submit::accepted);
    CHECK(io.statistics().queued == 2);
    CHECK(io.submit(request) == Submit::full);
    mock.dispatch();
    CHECK(io.statistics().in_flight == 2);
    CHECK(mock.post(second));
    CHECK(mock.post(first));
    CHECK(mock.drain(0) == 0);
    CHECK(mock.drain(1) == 1);
    CHECK(io.try_receive(buffer, out) == Receive::ready);
    CHECK(out.ticket == second && out.bytes == 5 && !out.error);
    CHECK(std::equal(buffer.begin(), buffer.begin() + 5, source.begin() + 75));
    CHECK(io.try_receive(buffer, out) == Receive::empty);
    CHECK(mock.drain() == 1);
    CHECK(io.try_receive({}, out) == Receive::too_short);
    CHECK(out.bytes == 29 && io.statistics().ready == 1);
    CHECK(!mock.post(first));
    CHECK(io.try_receive(buffer, out) == Receive::ready);
    CHECK(out.request == request && out.ticket == first && !out.error);
    CHECK(std::equal(buffer.begin(), buffer.begin() + out.bytes, source.begin() + 11));

    CHECK(io.submit(request, &first) == Submit::accepted);
    mock.dispatch();
    CHECK(mock.post(first, Mock::Outcome::failure));
    CHECK(mock.drain() == 1);
    CHECK(io.try_receive({}, out) == Receive::ready);
    CHECK(out.error && !out.bytes);

    CHECK(io.submit(request, &second) == Submit::accepted);
    mock.dispatch();
    CHECK(mock.post(second));
    CHECK(mock.drain() == 1);
    CHECK(io.advance_generation(9));
    CHECK(io.try_receive(buffer, out) == Receive::empty);
    const auto stats = io.statistics();
    CHECK(stats.available == 2 && stats.submitted == 4 && stats.completed_useful == 2);
    CHECK(stats.failed == 1 && stats.late_completions_discarded == 1);
    CHECK(stats.wasted_bytes_saved == 0 && stats.cancel_attempts == 0);
    balanced(stats, 2);
}
