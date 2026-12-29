#include "mock.hpp"

#include <limits>
#include <stdexcept>

using namespace wsf;

namespace {
bool invalid(PolicyConfig config) {
    try {
        PressurePolicy policy(config);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}
} // namespace

int main() {
    CHECK(invalid({}));
    CHECK(invalid({0, 1, 2}));
    CHECK(invalid({2, 2, 3}));
    CHECK(invalid({1, 2, 2}));
    CHECK(invalid({3, 2, 1}));
    CHECK(invalid({1, 2, 3, 0}));
    PressurePolicy policy(test::config);
    const auto check = [&](std::uint64_t free_bytes, std::uint64_t epoch,
                           Pressure pressure, Decision decision) {
        auto actual = policy.decide(free_bytes, epoch);
        CHECK(actual.pressure == pressure && actual.decision == decision);
    };
    check(200, 0, Pressure::Normal, Decision::Idle);
    check(199, 0, Pressure::Low, Decision::Scan);
    check(200, 1, Pressure::Low, Decision::Cooldown);
    check(299, 3, Pressure::Low, Decision::Scan);
    check(100, 4, Pressure::Low, Decision::Cooldown);
    check(99, 4, Pressure::Critical, Decision::Scan);
    check(99, 4, Pressure::Critical, Decision::Cooldown);
    check(300, 5, Pressure::Normal, Decision::Idle);
    check(250, 5, Pressure::Normal, Decision::Idle);
    check(0, 6, Pressure::Critical, Decision::Cooldown);
    check(300, 5, Pressure::Critical, Decision::StaleEpoch);
    check(0, 7, Pressure::Critical, Decision::Scan);
    check(100, 8, Pressure::Low, Decision::Cooldown);
    check(299, 10, Pressure::Low, Decision::Scan);
    check(300, 10, Pressure::Normal, Decision::Idle);

    const auto last = std::numeric_limits<std::uint64_t>::max();
    check(0, last - 2, Pressure::Critical, Decision::Scan);
    check(0, last, Pressure::Critical, Decision::Cooldown);
    check(0, 0, Pressure::Critical, Decision::StaleEpoch);
    PressurePolicy immediate({1, 2, 3, 1, 0});
    CHECK(immediate.decide(0, 0).decision == Decision::Scan);
    CHECK(immediate.decide(0, 0).decision == Decision::Scan);
}
