#include "support.hpp"

namespace test {

template<class Weight>
void compare_threads(opt8bit::Algorithm algorithm, opt8bit::Rounding rounding) {
    constexpr std::size_t n = 129 * opt8bit::block_size + 19;
    const opt8bit::Parameters p{.beta2 = 0.98f, .weight_decay = 0.25f, .max_grad_norm = 1.5f};
    opt8bit::Optimizer serial(n, algorithm, p, {1, 32, rounding, 91572});
    opt8bit::Optimizer parallel(n, algorithm, p, {4, 7, rounding, 91572});
    std::vector<Weight> a(n, Weight(0.375f)), b(a);
    std::vector<float> g(n);
    for (int t = 0; t < 20; ++t) {
        test::fill(g, 971u * t);
        const float rate = 0.001f * (20 - t);
        serial.step(a, g, rate);
        parallel.step(b, g, rate);
        CHECK(test::identical(a, b));
        test::compare_state(serial, parallel);
    }
}

} // namespace test

int main() {
    for (auto algorithm : test::algorithms) {
        test::compare_threads<float>(algorithm, opt8bit::Rounding::nearest_even);
        test::compare_threads<opt8bit::BFloat16>(algorithm, opt8bit::Rounding::nearest_even);
        test::compare_threads<opt8bit::BFloat16>(algorithm, opt8bit::Rounding::stochastic);
    }
}
