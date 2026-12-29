#include "check.hpp"
#include "conf_depth/features.hpp"

#include <array>
#include <limits>

int main() {
    const auto f = conf_depth::extract_features(std::array{0.5, 0.25, 0.125, 0.0});
    CHECK(f);
    CHECK(f->confidence == 0.5);
    CHECK(f->margin == 0.25);
    CHECK(test::close(f->entropy, 1.375 * std::log(2.0)));

    const auto one = conf_depth::extract_features(std::array{0.75});
    CHECK(one);
    CHECK(one->margin == 0.75);
    CHECK(test::close(one->entropy, -0.75 * std::log(0.75)));

    const auto tied = conf_depth::extract_features(std::array{0.4f, 0.4f, 0.2f});
    CHECK(tied);
    CHECK(tied->margin == 0.0);
    CHECK(test::close(tied->confidence, 0.4, 1e-7));

    std::array<double, 1000> uniform{};
    uniform.fill(0.001);
    const auto all = conf_depth::extract_features(uniform);
    CHECK(all);
    CHECK(test::close(all->entropy, std::log(1000.0)));

    const auto certain = conf_depth::extract_features(std::array{1.0, 0.0, 0.0});
    CHECK(certain && certain->entropy == 0.0);

    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<double>::infinity();
    CHECK(!conf_depth::extract_features(std::span<const double>{}));
    CHECK(!conf_depth::extract_features(std::array{0.0, 0.0}));
    CHECK(!conf_depth::extract_features(std::array{0.1, 0.2}));
    CHECK(!conf_depth::extract_features(std::array{0.5, -0.1}));
    CHECK(!conf_depth::extract_features(std::array{1.1}));
    CHECK(!conf_depth::extract_features(std::array{0.7, 0.4}));
    CHECK(!conf_depth::extract_features(std::array{0.7f, 0.4f}));
    CHECK(!conf_depth::extract_features(std::array{0.5, nan}));
    CHECK(!conf_depth::extract_features(std::array{nan}));
    CHECK(!conf_depth::extract_features(std::array{inf}));
}
