#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <random>

namespace test {

// Independent byte-scale oracle. The two intermediate ranges retain history.
pin_mon::Tier tier_for(int headroom, pin_mon::Tier previous) {
    using enum pin_mon::Tier;
    if (headroom >= 43) {
        return PinnedLocked;
    }
    if (headroom >= 32) {
        return previous == PinnedLocked ? PinnedLocked : PageableTier25;
    }
    if (headroom >= 22) {
        return PageableTier25;
    }
    if (headroom >= 12 && previous != ColdStorage) {
        return PageableTier25;
    }
    return ColdStorage;
}

} // namespace test

int main() {
    using enum pin_mon::Tier;
    pin_mon::PinBudgetController controller({83, 19, 31, 43, 11, 22});
    std::mt19937 random(47213);
    std::array<std::uint64_t, 24> held{};
    auto tier = ColdStorage;
    std::uint64_t limit = 0;
    std::uint64_t rejected = 0;
    std::uint64_t downgraded = 0;
    std::uint64_t peak = 0;
    for (int i = 0; i < 100000; ++i) {
        const auto before = std::accumulate(held.begin(), held.end(), std::uint64_t{});
        if (random() % 4 == 0) {
            const auto available = random() % 193;
            const auto committed = random() % 161;
            const pin_mon::HostRamSample data{192, available, 144, committed, random() % 193};
            test::check(controller.update(data).telemetry == data);
            const int free = std::min(static_cast<int>(available), 144 - static_cast<int>(committed));
            tier = test::tier_for(free, tier);
            limit = static_cast<std::uint64_t>(std::clamp(static_cast<int>(available) - 19, 0, 83));
        } else {
            auto& entry = held[random() % held.size()];
            if (entry == 0) {
                const auto bytes = 1 + random() % 13;
                const bool expected = tier == PinnedLocked && before + bytes <= limit;
                test::check(controller.try_reserve_pin(bytes) == expected);
                if (expected) {
                    entry = bytes;
                } else {
                    ++rejected;
                }
            } else {
                test::check(controller.release_pin(entry));
                const auto target = tier == PinnedLocked ? limit : 0;
                const auto after = before - entry;
                downgraded += std::max(before, target) - std::max(after, target);
                entry = 0;
            }
        }
        const auto current = std::accumulate(held.begin(), held.end(), std::uint64_t{});
        peak = std::max(peak, current);
        const auto actual = controller.snapshot();
        test::check(actual.current_pinned == current && actual.peak_pinned == peak);
        test::check(actual.tier == tier && actual.max_pin_bytes == limit);
        test::check(actual.rejected_attempts == rejected && actual.downgraded_bytes == downgraded);
    }
    for (const auto entry : held) {
        test::check(controller.release_pin(entry));
    }
    test::check(controller.snapshot().current_pinned == 0);
}
