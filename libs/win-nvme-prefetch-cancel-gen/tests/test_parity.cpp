#include "check.hpp"

#include <algorithm>
#include <random>

using namespace test;

int main() {
    constexpr std::uint32_t capacity = 17;
    constexpr auto source = pattern<1024>();
    Mock mock({capacity, 128}, source);
    auto& io = mock.io;
    std::mt19937 random(812);
    std::array<Ticket, capacity> tickets{};
    std::array<Request, capacity> requests{};
    std::array<std::byte, 128> buffer{};
    Statistics expected{};
    std::uint64_t gen = 0;
    for (int round = 0; round < 4000; ++round) {
        const auto count = 1 + random() % capacity;
        const bool stale = (random() % 3) != 0;
        const auto issued = stale ? random() % (count + 1) : count;
        const auto posted = stale ? random() % (issued + 1) : 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            if (i == issued) mock.dispatch();
            const std::uint32_t bytes = 1 + random() % 128;
            requests[i] = {i, gen, random() % 1100, bytes};
            CHECK(io.submit(requests[i], &tickets[i]) == Submit::accepted);
            ++expected.submitted;
            if (i >= issued) {
                ++expected.canceled_before_start;
                expected.wasted_bytes_saved += bytes;
            }
        }
        if (issued == count) mock.dispatch();
        for (std::size_t i = 0; i < posted; ++i) CHECK(mock.post(tickets[i]));
        if (stale) {
            CHECK(io.advance_generation(++gen));
            expected.cancel_attempts += issued;
            expected.cancel_not_found += posted;
            expected.late_completions_discarded += posted;
            mock.dispatch();
        }
        for (auto i = issued; i-- > posted;) {
            const auto& req = requests[i];
            if (!stale || random() % 4 == 0) {
                CHECK(mock.post(tickets[i], Mock::Outcome::success));
                if (stale) ++expected.late_completions_discarded;
            } else {
                const auto partial = req.offset + req.bytes <= source.size()
                    ? static_cast<std::uint32_t>(random() % req.bytes) : 0u;
                CHECK(mock.post(tickets[i], Mock::Outcome::automatic, partial));
                ++expected.canceled_in_flight;
                expected.wasted_bytes_saved += req.bytes - partial;
            }
        }
        CHECK(mock.drain() == issued);
        Completion result;
        if (!stale) {
            for (auto i = count; i-- > 0;) {
                CHECK(io.try_receive(buffer, result) == Receive::ready);
                CHECK(result.ticket == tickets[i] && result.request == requests[i]);
                CHECK(!result.error);
                const auto offset = std::min<std::size_t>(source.size(), requests[i].offset);
                const auto length = std::min<std::size_t>(requests[i].bytes, source.size() - offset);
                CHECK(length == result.bytes);
                CHECK(std::equal(buffer.begin(), buffer.begin() + length, source.begin() + offset));
                ++expected.completed_useful;
            }
        }
        CHECK(io.try_receive(buffer, result) == Receive::empty);
        const auto actual = io.statistics();
        balanced(actual, capacity);
        CHECK(actual.available == capacity && !actual.failed && !actual.cancel_errors);
        CHECK(actual.submitted == expected.submitted);
        CHECK(actual.completed_useful == expected.completed_useful);
        CHECK(actual.canceled_before_start == expected.canceled_before_start);
        CHECK(actual.canceled_in_flight == expected.canceled_in_flight);
        CHECK(actual.late_completions_discarded == expected.late_completions_discarded);
        CHECK(actual.wasted_bytes_saved == expected.wasted_bytes_saved);
        CHECK(actual.cancel_attempts == expected.cancel_attempts);
        CHECK(actual.cancel_not_found == expected.cancel_not_found);
    }
}
