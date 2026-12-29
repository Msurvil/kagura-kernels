#include "check.hpp"
#include "qhess/diagonal.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    std::array positive{1.0, 3.0, 5.0};
    qhess::regularize(positive, 0.5);
    test::check(positive == std::array{2.5, 4.5, 6.5});

    std::array noisy{-9.0, 0.0, 12.0};
    qhess::regularize(noisy, 0.25);
    test::check(noisy == std::array{1.0, 1.0, 13.0});

    for (double damp : {0.0, 0.01, 1.0}) {
        std::array degenerate{-1.0, 0.0, -0.0};
        qhess::regularize(degenerate, damp);
        for (double value : degenerate) {
            test::check(value > 0 && std::isfinite(value));
        }
    }
    std::array unchanged{0.125, 12.0};
    const auto before = unchanged;
    qhess::regularize(unchanged, 0);
    test::check(before == unchanged);

    constexpr double max_value = std::numeric_limits<double>::max();
    std::array huge{max_value / 2, max_value / 2, max_value / 2};
    qhess::regularize(huge, 0.5);
    test::check(huge[1] == max_value * 0.75);
    const auto saved = huge;
    test::throws<std::overflow_error>([&] { qhess::regularize(huge, 1); });
    test::check(huge == saved);
}
