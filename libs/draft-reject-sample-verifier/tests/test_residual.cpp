#include "test.hpp"

#include <algorithm>

int main() {
    for (auto backend : {dr::Backend::scalar, dr::Backend::automatic}) {
        dr::Sampler sampler(8, backend);
        const auto p = test::row({0, 2, 1, 2, 0, 0, 3, 0});
        const auto q = test::row({3, 0, 2, 1, 1, 0, 1, 0});
        const std::array cdf{0., 0.25, 0.25, 0.375, 0.375, 0.375, 0.625, 0.625};
        CHECK(sampler.prepare_residual(p, q) == 0.625);
        CHECK(std::ranges::equal(sampler.cdf(), cdf));
        CHECK(sampler.draw(0) == 1);
        CHECK(sampler.draw(std::nextafter(0.4, 0.0)) == 1);
        CHECK(sampler.draw(0.4) == 3);
        // The binary64 representation of 0.6 is just below 3/5. A rounded
        // product with 5/8 would hit 3/8 and skip token 3.
        CHECK(sampler.draw(0.6) == 3);
        CHECK(sampler.draw(std::nextafter(0.6, 1.0)) == 6);
        CHECK(sampler.draw(std::nextafter(1.0, 0.0)) == 6);
        CHECK(sampler.prepare(p) == 1.0);
        CHECK(sampler.draw(0.25) == 2 && sampler.draw(0.625) == 6);
        CHECK(sampler.prepare_residual(p, p) == 0.0);
        CHECK(std::ranges::all_of(sampler.cdf(), [](double x) { return x == 0; }));
        test::expect_throw<std::domain_error>([&] { (void)sampler.draw(0.5); });

        dr::Sampler subnormal(4, backend);
        const auto a = test::row({1, 0, test::tiny, 0});
        const auto b = test::row({1, test::tiny, 0, 0});
        CHECK(subnormal.prepare_residual(a, b) == test::tiny);
        CHECK(subnormal.draw(0) == 2 && subnormal.draw(std::nextafter(1.0, 0.0)) == 2);
    }
}
