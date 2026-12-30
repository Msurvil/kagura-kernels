#include "support.hpp"

int main() {
    lora::Options config{lora::Method::TIES};
    config.keep_fraction = 1;
    const auto votes = test::row_delta(config, {
        {1, -6, 10, 0, 0, -4, 10, 0, 3},
        {3, -2, -2, 0, 8,  2,  2, 0, 5},
        {-100, 42, 0, 0, 0, -8, 0, 1, -1}});
    CHECK(votes == test::Vector({2, -4, 0, 0, 8, -6, 6, 1, 4}));
    config.keep_fraction = 0.5;
    const std::vector<test::Vector> input{{1, 4, -4, 4, 3, 6}, {1, -7, -6, 2, 9, 3}};
    CHECK(test::row_delta(config, input) == test::Vector({0, 0, -5, 0, 9, 6}));
    config.keep_fraction = 0.01;
    CHECK(test::row_delta(config, input) == test::Vector({0, 0, 0, 0, 9, 6}));
    config.keep_fraction = 0;
    CHECK(test::row_delta(config, input) == test::Vector(6));

    config.keep_fraction = 0.07;
    const test::Vector repeated(100, 1);
    auto seven = test::row_delta(config, {repeated, repeated});
    CHECK(std::count(seven.begin(), seven.end(), 1.0) == 7 && seven[6] == 1 && seven[7] == 0);

    // The cutoff is global per adapter, including across row boundaries.
    test::Vector matrix{8, 7, 6, 5, 4, 3, 2, 1}, eye = test::identity(2);
    const lora::Adapter<double> x{matrix, eye, 2, 2};
    const std::array inputs{x, x};
    config.keep_fraction = 0.5;
    lora::Workspace<double> work({2, 4, 2}, inputs, config);
    test::Vector delta(8);
    work.delta(inputs, delta);
    CHECK(delta == test::Vector({8,7,6,5,0,0,0,0}));
}
