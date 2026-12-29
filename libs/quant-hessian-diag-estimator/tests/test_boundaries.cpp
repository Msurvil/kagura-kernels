#include "check.hpp"
#include "qhess/allocation.hpp"
#include "qhess/diagonal.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using Invalid = std::invalid_argument;
    using Overflow = std::overflow_error;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double largest = std::numeric_limits<double>::max();
    const std::array pair{1.0, 2.0};
    const std::array one{1.0};
    const std::array bad{3.0, nan};
    const std::array extreme{2.0, largest};
    const std::array negative{1.0, -1.0};
    std::array<double, 2> out{};

    test::throws<Invalid>([] { (void)qhess::InputDiagonal(0); });
    qhess::InputDiagonal input(2);
    test::throws<std::logic_error>([&] { (void)input.diagonal(); });
    input.observe(pair);
    test::throws<Invalid>([&] { input.observe(one); });
    test::throws<Invalid>([&] { input.observe(bad); });
    test::throws<Invalid>([&] { input.observe(pair, inf); });
    test::throws<Invalid>([&] { input.observe(pair, -0.5); });
    test::throws<Overflow>([&] { input.observe(extreme); });
    test::check(input.samples() == 1 && input.diagonal()[0] == 2 && input.diagonal()[1] == 8);
    test::throws<Invalid>([&] { input.expand(pair, out); });
    test::throws<Invalid>([&] { input.expand(std::array{nan}, out); });
    test::throws<Overflow>([&] { input.expand(std::array{largest}, out); });
    input.reset();
    test::throws<std::logic_error>([&] { (void)input.diagonal(); });

    test::throws<Invalid>([] { (void)qhess::Hutchinson(0); });
    qhess::Hutchinson probe(2);
    const auto incomplete = [](auto z, auto hz) { hz[0] = z[0]; };
    test::throws<Invalid>([&] { probe.estimate(out, 0, 0, incomplete); });
    test::throws<Invalid>([&] { probe.estimate({}, 1, 0, incomplete); });
    test::throws<Invalid>([&] { probe.estimate(out, 1, 0, incomplete); });
    test::throws<Overflow>([&] {
        probe.estimate(out, 1, 0, [&](auto z, auto hz) {
            hz[0] = largest * z[0];
            hz[1] = largest * z[1];
        });
    });
    test::check(probe.estimate(out, 3, 0, [](auto z, auto hz) {
        hz[0] = z[0];
        hz[1] = z[1];
    }) == 2.0);

    test::throws<Invalid>([] { qhess::regularize({}); });
    test::throws<Invalid>([&] { qhess::regularize(out, -0.1); });
    test::throws<Invalid>([&] { qhess::regularize(out, nan); });
    out[0] = inf;
    test::throws<Invalid>([&] { qhess::regularize(out); });

    std::array<qhess::ErrorCurve, 1> terms{};
    test::throws<Invalid>([] { (void)qhess::estimate_sensitivity({}, {}); });
    test::throws<Invalid>([&] { (void)qhess::estimate_sensitivity(pair, one); });
    test::throws<Invalid>([&] { (void)qhess::estimate_sensitivity(pair, pair, terms); });
    test::throws<Invalid>([&] { (void)qhess::estimate_sensitivity(pair, negative); });
    test::throws<Invalid>([&] { (void)qhess::estimate_sensitivity(pair, bad); });
    test::throws<Invalid>([&] { (void)qhess::estimate_sensitivity(bad, pair); });
    test::throws<Overflow>([&] { (void)qhess::estimate_sensitivity(extreme, pair); });

    for (auto invalid : {qhess::Sensitivity{}, qhess::Sensitivity{8, {2, 3, 1, 0}},
                         qhess::Sensitivity{8, {inf, 0, 0, 0}}, qhess::Sensitivity{8, {1, 0, 0, -1}}}) {
        const std::array rows{qhess::Expert{0, 0, invalid}};
        test::throws<Invalid>([&] { (void)qhess::AllocationTable(rows); });
    }
    test::throws<Overflow>([&] {
        (void)qhess::Sensitivity{1, {largest, 0, 0, 0}}.delta_error_per_byte();
    });
}
