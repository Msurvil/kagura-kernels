#include "check.hpp"

#include <limits>
#include <stdexcept>

using namespace test;

int main() {
    constexpr auto max_gen = std::numeric_limits<std::uint64_t>::max();
    constexpr auto max_offset = std::numeric_limits<std::int64_t>::max();
    for (Config cfg : {Config{0, 1}, Config{1, 0}, Config{UINT32_MAX, UINT32_MAX}}) {
        bool rejected = false;
        try { Mock unused(cfg, {}); }
        catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
    Mock mock({1, 2, max_gen - 1}, {});
    auto& io = mock.io;
    CHECK(!io.advance_generation(0));
    CHECK(!io.advance_generation(max_gen - 1));
    CHECK(io.submit({1, max_gen, 0, 1}) == Submit::stale);
    CHECK(io.advance_generation(max_gen));
    CHECK(!io.advance_generation(0) && !io.advance_generation(max_gen));
    CHECK(io.generation() == max_gen);
    CHECK(io.submit({1, 3, 0, 2}) == Submit::stale);
    CHECK(io.submit({1, max_gen, 0, 0}) == Submit::invalid);
    CHECK(io.submit({1, max_gen, 0, 3}) == Submit::invalid);
    CHECK(io.submit({1, max_gen, max_gen, 2}) == Submit::invalid);
    CHECK(io.submit({1, max_gen, max_offset, 2}) == Submit::invalid);
    Ticket ticket;
    CHECK(io.submit({UINT32_MAX, max_gen, max_offset, 1}, &ticket) == Submit::accepted);
    mock.dispatch();
    CHECK(!mock.post({UINT32_MAX, ticket.sequence}));
    CHECK(!mock.post({}, Mock::Outcome::aborted));
    CHECK(!mock.post(ticket, Mock::Outcome::success, 1));
    CHECK(mock.post(ticket));
    CHECK(mock.drain() == 1);
    Completion out;
    CHECK(io.try_receive({}, out) == Receive::ready);
    CHECK(out.request.layer_id == UINT32_MAX && !out.bytes && !out.error);
    CHECK(io.statistics().submitted == 1);
    balanced(io.statistics(), 1);
}
