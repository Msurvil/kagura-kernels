#include "check.hpp"

#include <pcie_moe/balancer.hpp>

#include <array>
#include <limits>
#include <stdexcept>

namespace {

template<class Error, class F>
bool throws_expected(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double largest = std::numeric_limits<double>::max();
    const pcie_moe::Workload w{1, 0, 0, 1024};
    pcie_moe::SplitBalancer c;
    CHECK(::throws_expected<std::out_of_range>([&] { (void)c.decide(40, w); }));
    CHECK(::throws_expected<std::out_of_range>([&] { (void)c.state(40); }));
    CHECK(!c.observe(40, w, 0.5, {}));
    CHECK(c.observe(0, w, 0.25, {100, 90, 20, 10, 10}));
    const auto before = c.state(0);
    for (const double invalid : {nan, -inf, inf, -1.0}) {
        CHECK(!c.observe(0, w, invalid, {}));
        CHECK(!c.observe(0, w, 0.5, {invalid, 12}));
        CHECK(!c.observe(0, w, 0.5, {12, invalid}));
        CHECK(!c.observe(0, w, 0.5, {12, 12, invalid}));
        CHECK(!c.observe(0, w, 0.5, {12, 12, 1, invalid}));
        CHECK(!c.observe(0, w, 0.5, {12, 12, 1, 2, invalid}));
        CHECK(::throws_expected<std::invalid_argument>([&] {
            (void)pcie_moe::SplitBalancer({invalid, 10, 10});
        }));
    }
    CHECK(!c.observe(0, w, 1.01, {}));
    CHECK(c.state(0).last_alpha == before.last_alpha);
    CHECK(c.state(0).slack_ns == before.slack_ns);
    CHECK(c.state(0).rates.cpu_moe_gbps == before.rates.cpu_moe_gbps);
    CHECK(c.state(0).integral == before.integral);
    CHECK(::throws_expected<std::invalid_argument>([&] {
        (void)pcie_moe::feed_forward(w, {10, 0, 20});
    }));
    constexpr std::array<pcie_moe::Tuning, 7> bad{{
        {0}, {1.01}, {1, nan}, {1, 0, -1}, {1, 0, 0, 0},
        {1, 0, 0, 1.1}, {1, 0, 0, 1, 0.5}}};
    for (const auto tuning : bad) {
        CHECK(::throws_expected<std::invalid_argument>([&] {
            (void)pcie_moe::SplitBalancer({}, tuning);
        }));
    }
    CHECK(pcie_moe::feed_forward(w, {largest, largest, largest}) == 0.5);
    CHECK(c.observe(0, w, 1.0, {0, largest, 0, largest, 0}));
    CHECK(c.decide(0, w).alpha_pi >= 0.0 && c.decide(0, w).alpha_pi <= 1.0);
}
