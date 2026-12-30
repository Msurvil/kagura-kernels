#include "support.hpp"

#include <numbers>

int main() {
    lora::Options config{lora::Method::SLERP};
    const test::Vector x{2, 0, 0}, y{0, 3, 0}, z{0, 0, 4}, zero(3);
    config.t = 0;
    CHECK(test::row_delta(config, {x, y}) == x);
    config.t = 1;
    CHECK(test::row_delta(config, {x, y}) == y);
    CHECK(test::row_delta(config, {x, y, z}) == z);
    config.t = 0.25;
    const double theta = std::numbers::pi / 8;
    const test::Vector expected{2 * std::cos(theta), 3 * std::sin(theta), 0};
    CHECK(test::error(expected, test::row_delta(config, {x, y})) < 1e-14);
    CHECK(test::row_delta(config, {x, zero}) == test::Vector({1.5, 0, 0}));
    CHECK(test::row_delta(config, {x, {4, 0, 0}}) == test::Vector({2.5, 0, 0}));
    config.t = 0.5;
    CHECK(test::row_delta(config, {x, {-2, 0, 0}}) == zero);
    CHECK(test::row_delta(config, {x, {2, 1e-11, 0}}) == test::Vector({2, 5e-12, 0}));
    CHECK(test::error(test::Vector{1, 1.5, std::sqrt(8.0)},
                      test::row_delta(config, {x, y, z})) < 1e-14);

    for (double scale : {1e-200, 1e200}) {
        const test::Vector diagonal{scale / std::sqrt(2.0), scale / std::sqrt(2.0)};
        const auto arc = test::row_delta(config, {{scale, 0}, {0, scale}});
        CHECK(test::error(diagonal, arc) < 1e-14);
    }
    test::Data<double> data(9, 13, {3, 3});
    for (std::size_t k = 0; k < 2; ++k) {
        config.t = double(k);
        lora::Shape shape{9, 13, 3};
        lora::Workspace<double> work(shape, data.inputs, config);
        test::Result<double> result(shape, work, data.inputs);
        CHECK(test::error(test::multiply(shape, data.a[k], data.b[k]), result.reconstructed) < 1e-13);
    }
}
