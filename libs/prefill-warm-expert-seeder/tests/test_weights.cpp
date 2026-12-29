#include "check.hpp"

#include <initializer_list>
#include <limits>

namespace ws = warm_seeder;

namespace test {
void weights(ws::Weighting weighting, std::initializer_list<double> expected) {
    ws::Histogram histogram(1, 1, expected.size(), weighting);
    std::size_t pos = 0;
    double sum = 0;
    for (double value : expected) {
        CHECK(test::near(histogram.token_weight(pos), value));
        test::add(histogram, 0, pos++, 0);
        sum += value;
    }
    CHECK(test::near(histogram.utility(0)[0], sum));
    CHECK(histogram.frequency(0)[0] == expected.size());
}
} // namespace test

int main() {
    using ws::Weighting;
    test::weights(Weighting::uniform(), {1, 1, 1, 1});
    test::weights(Weighting::exponential(1), {0.125, 0.25, 0.5, 1});
    test::weights(Weighting::exponential(2), {0.5, std::sqrt(0.5), 1});
    test::weights(Weighting::exponential(0.0001), {0, 0, 1});
    test::weights(Weighting::linear_tail(3, 4), {1, 1, 2, 3, 4});
    test::weights(Weighting::linear_tail(1, 8), {1, 1, 8});
    test::weights(Weighting::linear_tail(200, 5), {3, 5});
    test::weights(Weighting::dual_window(2, 0.25f, 2, 3), {0.25, 0.25, 0, 3, 3});
    test::weights(Weighting::dual_window(3, 2, 2, 3), {2, 2, 5, 3});
    test::weights(Weighting::dual_window(0, 0, 1, 2), {0, 0, 2});
    const auto largest = std::numeric_limits<std::size_t>::max();
    test::weights(Weighting::dual_window(largest, 1, largest, 3), {4});
    test::weights(Weighting::linear_tail(largest, 3), {});
}
