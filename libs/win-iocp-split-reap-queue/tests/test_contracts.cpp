#include "support.hpp"

#include <limits>
#include <stdexcept>

using namespace test;

int main() {
    constexpr auto limit = SplitReapIoEngine::max_depth;
    const auto data = pattern(128);
    for (const auto depth : {QueueDepths{0, 1}, QueueDepths{1, 0},
                             QueueDepths{limit + 1, 2}, QueueDepths{1, limit + 1}}) {
        bool rejected = false;
        try {
            SplitReapIoEngine invalid(SimulatedDevice{data}, depth);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }

    std::array<std::byte, 16> a{}, b{}, c{}, extra{};
    SplitReapIoEngine io(SimulatedDevice{data}, {1, 2});
    constexpr auto fg = Lane::Foreground;
    constexpr auto bg = Lane::Background;
    constexpr auto max_end = std::numeric_limits<std::int64_t>::max();
    for (const auto rejected : {
        io.submit(static_cast<Lane>(42), 0, a),
        io.submit(fg, 0, {}),
        io.submit(bg, std::numeric_limits<std::uint64_t>::max(), c),
        io.submit(fg, max_end - a.size() + 1, a)}) {
        CHECK(!rejected && rejected.status == SubmitStatus::InvalidRequest);
        CHECK(rejected.token.sequence == 0);
    }

    auto first = io.submit(bg, 0, a);
    auto second = io.submit(bg, 32, b);
    CHECK(first && second && first.token != second.token);
    CHECK(io.submit(bg, 0, extra).status == SubmitStatus::QueueFull);
    auto third = io.submit(fg, 64, c);
    CHECK(third && third.token != first.token);
    CHECK(io.submit(fg, 0, extra).status == SubmitStatus::QueueFull);
    expect(io, third, c.size());
    CHECK(!io.reap_foreground());
    CHECK(io.submit(bg, 0, extra).status == SubmitStatus::QueueFull);
    expect(io, first, a.size());
    auto reused = io.submit(bg, max_end - extra.size(), extra);
    CHECK(reused && reused.token != first.token);
    expect(io, second, b.size());
    expect(io, reused, 0);
    CHECK(std::equal(a.begin(), a.end(), data.begin()));
    CHECK(std::equal(b.begin(), b.end(), data.begin() + 32));
    CHECK(std::equal(c.begin(), c.end(), data.begin() + 64));
    CHECK(!io.reap_background());

    SplitReapIoEngine largest(SimulatedDevice{data}, {limit, 1});
    expect(largest, largest.submit(fg, 0, a), a.size());
}
