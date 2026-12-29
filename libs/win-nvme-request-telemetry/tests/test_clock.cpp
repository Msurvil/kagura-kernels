#include "check.hpp"
#include "nvme_telemetry/clock.hpp"

using namespace nvme_telemetry;

int main() {
    constexpr auto limit = test::limit;
    CHECK(ticks_to_ns(77, 0) == 0);
    CHECK(ticks_to_ns(0, 10'000'000) == 0);
    CHECK(ticks_to_ns(10'000'001, 10'000'000) == 1'000'000'100);
    CHECK(ticks_to_ns(2, 3) == 666'666'666);
    CHECK(ticks_to_ns(4'444'444'444'444, 3'579'545) == 1'241'622'732'622'162);
    CHECK(ticks_to_ns(limit, 10'000'000) == limit);
    CHECK(ticks_to_ns(limit, 999'999'999) == limit);
    CHECK(ticks_to_ns(limit, 1'000'000'000) == limit);
    CHECK(ticks_to_ns(limit, 1'000'000'001) == 18'446'744'055'262'807'559ULL);
    CHECK(ticks_to_ns(limit, 345'678'987'654'321) == 53'363'799'167'788);
    CHECK(ticks_to_ns(limit / 2, limit) == 499'999'999);
    CHECK(ticks_to_ns(limit - 1, limit) == 999'999'999);
    CHECK(ticks_to_ns(limit, limit - 1) == 1'000'000'000);
    CHECK(ticks_to_ns(1'234'567'890'123'456'789, 99'999'999'999'999'999) == 12'345'678'901);

    MockClock mock(0, 7);
    CHECK(mock.now_ns() == 0);
    mock.advance(3);
    CHECK(mock.now_ns() == 10);
    mock.advance(limit);
    CHECK(mock.now_ns() == limit);
    CHECK(mock.now_ns() == limit);

    const MonotonicClock clock;
    const auto start = clock.now_ns();
    auto last = start;
    for (int i = 0; i < 100'000; ++i) {
        const auto now = clock.now_ns();
        CHECK(last <= now);
        last = now;
    }
    CHECK(last > start);
}
