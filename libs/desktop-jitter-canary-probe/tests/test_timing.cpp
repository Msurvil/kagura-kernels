#include "check.hpp"
#include "../src/schedule.hpp"

#include <limits>

int main() {
    using namespace std::chrono_literals;
    using jitter_canary::detail::Tick;
    using jitter_canary::oversleep_us;
    static_assert(oversleep_us(80, 100) == 0);
    static_assert(oversleep_us(100, 100) == 0);
    static_assert(oversleep_us(125, 100) == 25);
    static_assert(oversleep_us(10, -10) == 20);
    static_assert(oversleep_us(std::numeric_limits<std::int64_t>::max(),
                              std::numeric_limits<std::int64_t>::min()) ==
                  std::numeric_limits<std::uint64_t>::max());

    constexpr Tick target{1ms};
    CHECK(jitter_canary::detail::next_deadline(target, Tick{999us}, 1ms) == Tick{2ms});
    CHECK(jitter_canary::detail::next_deadline(target, target, 1ms) == Tick{2ms});
    CHECK(jitter_canary::detail::next_deadline(target, Tick{1999us}, 1ms) == Tick{2ms});
    CHECK(jitter_canary::detail::next_deadline(target, Tick{2ms}, 1ms) == Tick{3ms});
    CHECK(jitter_canary::detail::next_deadline(target, Tick{8351us}, 1ms) == Tick{9ms});
    CHECK(jitter_canary::detail::next_deadline(target, Tick{8351us}, 5ms) == Tick{11ms});
}
