#include "support.hpp"

#include <limits>

int main() {
    const std::array<float, 2> x{3, 4}, y{0, 4}, z{0, 0}, weights{4, 1}, opposite{-3, -4};
    const auto m = iq::evaluate(x, y);
    CHECK(m && m->mse == 4.5);
    CHECK(std::abs(m->cosine - 0.8) < 1e-14);
    CHECK(std::abs(m->sqnr_db - 10 * std::log10(25.0 / 9)) < 1e-13);
    const auto weighted = iq::evaluate(x, y, weights);
    CHECK(weighted && weighted->mse == 7.2);
    CHECK(std::abs(weighted->cosine - 4 / std::sqrt(52.0)) < 1e-14);
    CHECK(iq::evaluate(x, opposite)->cosine == -1);
    CHECK(iq::evaluate(x, z)->cosine == 0);
    CHECK(iq::evaluate(z, z)->cosine == 1);
    CHECK(iq::evaluate(x, y, z)->mse == 0);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    CHECK(iq::evaluate(x, x)->sqnr_db == infinity);
    CHECK(iq::evaluate(z, x)->sqnr_db == -infinity);
    CHECK(!iq::evaluate({}, {}));
    CHECK(!iq::evaluate(x, std::span{y}.first(1)));
    CHECK(!iq::evaluate(x, y, std::span{x}.first(1)));
    CHECK(!iq::evaluate(x, y, opposite));
    const std::array<float, 2> invalid{std::numeric_limits<float>::quiet_NaN(), 1};
    CHECK(!iq::evaluate(invalid, x));
    CHECK(!iq::evaluate(x, invalid));
    CHECK(!iq::evaluate(x, y, invalid));
}
