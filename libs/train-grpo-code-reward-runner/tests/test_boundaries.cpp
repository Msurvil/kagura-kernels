#include "grpo/advantage.hpp"
#include "test.hpp"

#include <array>
#include <limits>

int main() {
    using Limits = std::numeric_limits<double>;
    using enum grpo::AdvantageMode;
    constexpr auto inf = Limits::infinity();
    constexpr auto nan_value = Limits::quiet_NaN();
    std::array<double, 33> oversized{};
    std::array<double, 3> undersized{};
    std::array group{0.0, 0.0, 1.0, 1.0};
    std::array out{42.0, 42.0, 42.0, 42.0};
    const auto original = out;
    CHECK(test::invalid([&] { grpo::normalize_advantages({}, {}); }));
    CHECK(test::invalid([&] { grpo::normalize_advantages(oversized, oversized); }));
    CHECK(test::invalid([&] { grpo::normalize_advantages(undersized, undersized); }));
    CHECK(test::invalid([&] { grpo::normalize_advantages(group, undersized); }));
    CHECK(test::invalid([&] { grpo::normalize_advantages(group, oversized); }));
    for (double bad : {inf, -inf, nan_value}) {
        group.back() = bad;
        CHECK(test::invalid([&] { grpo::normalize_advantages(group, out); }));
        CHECK(test::invalid([&] { grpo::normalize_advantages(group, out, {rank}); }));
    }
    group.back() = 1.0;
    for (double bad : {-0.1, inf, nan_value}) {
        CHECK(test::invalid([&] { grpo::normalize_advantages(group, out, {standard, bad}); }));
        CHECK(test::invalid([&] { grpo::normalize_advantages(group, out, {clipped, 0, bad}); }));
    }
    CHECK(test::invalid([&] { grpo::normalize_advantages(group, out, {clipped, 0, 0}); }));
    CHECK(test::invalid([&] {
        grpo::normalize_advantages(group, out, {static_cast<grpo::AdvantageMode>(99)});
    }));
    CHECK(out == original);

    const std::array expected{-1.0, -1.0, 1.0, 1.0};
    const auto check_spread = [&](double low, double high) {
        group = {low, low, high, high};
        grpo::normalize_advantages(group, out, {standard, 0});
        CHECK(out == expected);
    };
    check_spread(std::nextafter(1.0, 0.0), 1.0);
    check_spread(-1.0, std::nextafter(-1.0, 0.0));
    check_spread(-Limits::max(), Limits::max());
    check_spread(0, Limits::denorm_min());
    grpo::normalize_advantages(group, out, {standard, Limits::denorm_min()});
    CHECK(test::near(out[0], -1.0 / 3));
    grpo::normalize_advantages(group, out, {standard, Limits::max()});
    for (double a : out) {
        CHECK(a == 0.0);
    }
    group = {-0.0, 0.0, -0.0, 0.0};
    grpo::normalize_advantages(group, out);
    for (double a : out) {
        CHECK(a == 0.0 && !std::signbit(a));
    }
}
