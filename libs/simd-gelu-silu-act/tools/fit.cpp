// Reproduce the polynomial coefficients with a discrete Remez exchange.
// Compile separately with a C++20 compiler. No files are generated.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>

using Real = long double;

template <int degree, class Function>
void fit(Real radius, Function f) {
    constexpr int count = degree + 2; // coefficients and signed ripple
    constexpr int grid = 65536;
    std::array<Real, count> nodes{};
    for (int i = 0; i < count; ++i)
        nodes[i] = -radius * std::cos(std::numbers::pi_v<Real> * i / (count - 1));
    std::array<Real, count> solution{};
    Real worst = 0;
    for (int iter = 0; iter < 12; ++iter) {
        std::array<std::array<Real, count + 1>, count> matrix{};
        for (int i = 0; i < count; ++i) {
            auto& row = matrix[i];
            row[0] = 1;
            for (int j = 1; j <= degree; ++j)
                row[j] = row[j - 1] * nodes[i];
            row[degree + 1] = (i % 2) ? 1 : -1;
            row[count] = f(nodes[i]);
        }
        for (int j = 0; j < count; ++j) {
            for (int i = j + 1; i < count; ++i)
                if (std::abs(matrix[i][j]) > std::abs(matrix[j][j]))
                    std::swap(matrix[i], matrix[j]);
            const auto pivot = matrix[j][j];
            for (auto& value : matrix[j]) value /= pivot;
            for (int i = 0; i < count; ++i) {
                if (i == j) continue;
                const auto scale = matrix[i][j];
                for (int k = j; k <= count; ++k)
                    matrix[i][k] -= scale * matrix[j][k];
            }
        }
        for (int i = 0; i < count; ++i) solution[i] = matrix[i][count];

        // Keep the largest residual in each consecutive lobe of equal sign.
        std::array<Real, count> next{};
        Real peak = 0;
        int index = 0;
        worst = 0;
        for (int i = 0; i <= grid; ++i) {
            const Real x = radius * (2.0L * i / grid - 1);
            Real value = solution[degree];
            for (int j = degree - 1; j >= 0; --j) value = value * x + solution[j];
            const Real error = value - f(x);
            if (error * peak < 0) {
                ++index;
                peak = 0;
            }
            if (std::abs(error) > std::abs(peak)) {
                peak = error;
                next.at(index) = x;
            }
            worst = std::max(worst, std::abs(error));
        }
        if (index != count - 1) throw "lost alternation";
        if (nodes == next) break;
        nodes = next;
    }
    std::printf("degree %d, peak before rounding %.3Le\n", degree, worst);
    for (int i = degree; i >= 0; --i)
        std::printf("%.10ef\n", static_cast<float>(solution[i]));
}

int main() {
    fit<7>(0.347L, [](Real x) { return std::exp(x); });
    auto scaled = [](Real t) {
        const Real x = 4.5L / (t + 1.25L) - 2;
        return (x + 2) * 0.5L * std::exp(x * x / 2) *
               std::erfc(x / std::numbers::sqrt2_v<Real>);
    };
    fit<12>(1, scaled);
}
