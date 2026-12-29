#include "test.hpp"

#include <algorithm>
#include <bit>

namespace test {

void compare(std::size_t n, std::mt19937_64& rng) {
    std::vector<double> weights(n);
    for (double& x : weights) {
        x = rng() % 4 == 0 ? 0.0 : dr::uniform01(rng);
    }
    weights.back() = 1;
    const dr::Distribution p(weights);
    for (double& x : weights) {
        x = rng() % 3 == 0 ? 0.0 : dr::uniform01(rng);
    }
    weights.front() = 1;
    const dr::Distribution q(weights);
    const auto selected = dr::avx2_available() ? dr::Backend::avx2 : dr::Backend::scalar;
    dr::Sampler reference(n, dr::Backend::scalar), other(n, selected);
    CHECK(dr::Sampler(n).backend() == selected);
    for (bool residual : {false, true}) {
        const double a = residual ? reference.prepare_residual(p, q) : reference.prepare(p);
        const double b = residual ? other.prepare_residual(p, q) : other.prepare(p);
        CHECK(a == b);
        long double expected = 0;
        const long double tolerance = (n / 4 + 5) * std::numeric_limits<double>::epsilon();
        for (std::size_t i = 0; i < n; ++i) {
            const double x = p.probabilities()[i];
            expected += residual ? std::max(0.0, x - q.probabilities()[i]) : x;
            CHECK(std::abs(reference.cdf()[i] - expected) <= tolerance * expected);
            CHECK(std::bit_cast<std::uint64_t>(reference.cdf()[i]) ==
                  std::bit_cast<std::uint64_t>(other.cdf()[i]));
            CHECK(i == 0 || other.cdf()[i] >= other.cdf()[i - 1]);
        }
        if (a == 0.0) {
            continue;
        }
        for (int trial = 0; trial < 512; ++trial) {
            const double u = trial == 0 ? 0 : trial == 1 ? std::nextafter(1.0, 0.0) : dr::uniform01(rng);
            const auto token = other.draw(u);
            CHECK(token < n && reference.draw(u) == token);
            CHECK(std::fma(-u, a, other.cdf()[token]) > 0);
            CHECK(token == 0 || std::fma(-u, a, other.cdf()[token - 1]) <= 0);
        }
    }
    std::mt19937_64 engine_a(99), engine_b(99);
    const std::array proposals{q.mode(), p.mode()};
    const std::array draft{q, p};
    const std::array target{p, q, p};
    for (int i = 0; i < 16; ++i) {
        CHECK(reference.verify(proposals, draft, target, engine_a) ==
              other.verify(proposals, draft, target, engine_b));
    }
    CHECK(engine_a == engine_b);
}

} // namespace test

int main() {
    std::mt19937_64 rng(3001);
    for (std::size_t n = 1; n <= 65; ++n) {
        test::compare(n, rng);
    }
    for (std::size_t n : {127, 1001, 32768, 65536, 131069, 131070, 131071, 131072}) {
        test::compare(n, rng);
    }
}
