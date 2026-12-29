#include "check.hpp"
#include "prompt_skip/gate.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace ps = prompt_skip;

int main() {
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(std::invalid_argument, ps::Gate({0, 0}, 10));
    CHECK_THROWS(std::invalid_argument, ps::Gate({1, 2}, 10));
    for (float ratio : {-0.01f, 1.00001f, inf, nan}) {
        CHECK_THROWS(std::invalid_argument, ps::Gate({2, 1, 0, 0, 1, ratio}, 10));
    }
    for (float weight : {-1.0f, inf, nan}) {
        ps::Config bad;
        bad.weights.delta_norm = weight;
        CHECK_THROWS(std::invalid_argument, ps::Gate(bad, 10));
        CHECK_THROWS(std::invalid_argument, ps::score_tokens({}, {weight, 0, 0}, {}));
    }
    CHECK_THROWS(std::invalid_argument, ps::Gate({}, 0, static_cast<ps::Backend>(99)));

    ps::Gate gate({2, 1, 6, 1, 1, 0.5}, 6);
    CHECK_THROWS(std::out_of_range, gate.route(7, 1));
    CHECK_THROWS(std::out_of_range, gate.route(max_size, 1));
    CHECK_THROWS(std::out_of_range, gate.route(1, 2));
    CHECK_THROWS(std::out_of_range, gate.route(0, max_size));
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1));
    CHECK(gate.route(5, 1).skipped() == 0);
    CHECK(gate.route(6, 0).skipped() == 0);

    std::array<float, 6> x{nan, 1, 2, 3, 4, inf};
    std::array<float, 6> d{inf, 0, 1, 0, 1, nan};
    std::array<float, 12> p{0,0, 1,0, 1,0, 1,0, 1,0, 0,0};
    const ps::Features f{1, 2, x, p, d};
    CHECK(gate.route(6, 1, f).skipped() == 2);
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1, {max_size, 2, x, p, d}));
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1, {1, 0, x, p, d}));
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1, {1, 2, x, p, {}}));
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1, {1, 2, x, std::span(p).first(10), d}));
    CHECK_THROWS(std::invalid_argument, gate.route(6, 1, {1, 2, std::span(x).first(5), p, d}));
    for (float value : {nan, inf, -inf}) {
        d[4] = value;
        CHECK_THROWS(std::invalid_argument, gate.route(6, 1, f));
        d[4] = 1;
        x[1] = value;
        CHECK_THROWS(std::invalid_argument, gate.route(6, 1, f));
        x[1] = 1;
    }
    for (float value : {nan, inf, -1.0f, 0.0f, 0.99f, 1.1f}) {
        p[6] = value;
        CHECK_THROWS(std::invalid_argument, gate.route(6, 1, f));
    }
    p[6] = 1;
    CHECK(::test::same(gate.route(6, 1, f).indices, std::array{0, 2, 4, 5}));
}
