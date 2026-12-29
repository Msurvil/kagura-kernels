#include "check.hpp"
#include "../bench/synthetic.hpp"

#include <array>
#include <cmath>

namespace {

double reference_dot(std::span<const float> x, std::span<const float> y) {
    double sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum += double(x[i]) * y[i];
    }
    return sum;
}

void compare(moe::Shape shape, const moe::ExpertView& v) {
    const std::size_t d = v.input_width, h = shape.hidden, o = shape.output;
    std::vector<double> hidden(h);
    for (std::size_t t = 0; t < shape.tokens; ++t) {
        const auto x = v.input.subspan(t * d, d);
        for (std::size_t r = 0; r < h; ++r) {
            const double g = ::reference_dot(x, v.gate.subspan(r * d, d));
            const double u = ::reference_dot(x, v.up.subspan(r * d, d));
            hidden[r] = g * u / (1.0 + std::exp(-g));
            test::check(std::abs(hidden[r] - v.hidden[t * h + r]) < 1e-7);
        }
        for (std::size_t r = 0; r < o; ++r) {
            double result = 0;
            for (std::size_t i = 0; i < h; ++i) {
                result += hidden[i] * v.down[r * h + i];
            }
            test::check(std::abs(result - v.output[t * o + r]) < 1e-7);
        }
    }
}

} // namespace

int main() {
    moe::Pool pool(4);
    constexpr std::array<unsigned, 10> widths{1, 3, 7, 8, 9, 15, 16, 17, 32, 47};
    for (unsigned h : widths) {
        const moe::Shape shape{3, h, 13, 6, 5};
        synthetic::Data data(shape, widths);
        data.poison();
        moe::Projections op(shape, data.views);
        pool.run(op.work());
        for (const auto& v : data.views) {
            ::compare(shape, v);
        }
    }
}
