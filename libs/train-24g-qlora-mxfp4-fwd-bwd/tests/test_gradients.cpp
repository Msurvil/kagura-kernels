#include "support.hpp"

using namespace qlora;

template<Adapter T>
void verify(const char* label) {
    constexpr Shape shape{5, 35, 9, 2};
    constexpr double alpha = 4.5;
    test::Fixture<T> f(shape);
    f.run(Plan<T>(shape, alpha));

    // Differentiate the continuous loss at the actual stored values. In particular,
    // do not quantize the two perturbed BF16 values back to the same bit pattern.
    test::Fixture<double> ref(shape);
    ref.base = f.base;
    std::transform(f.a.begin(), f.a.end(), ref.a.begin(), test::widen<T>);
    std::transform(f.b.begin(), f.b.end(), ref.b.begin(), test::widen<T>);
    std::copy(f.x.begin(), f.x.end(), ref.x.begin());
    std::copy(f.dy.begin(), f.dy.end(), ref.dy.begin());
    Plan<double> plan(shape, alpha);
    Workspace<double> workspace(ref.scratch);
    const auto loss = [&] {
        plan.forward(ref.weights(), ref.x, ref.y, workspace);
        double result = 0;
        for (std::size_t i = 0; i < ref.y.size(); ++i)
            result += ref.y[i] * ref.dy[i];
        return result;
    };

    auto check = [&](const char* name, auto& params, const auto& grad) {
        constexpr double eps = 1e-4;
        double worst = 0;
        for (std::size_t i = 0; i < params.size(); ++i) {
            const auto original = params[i];
            params[i] = original + eps;
            const auto high = loss();
            params[i] = original - eps;
            const auto low = loss();
            params[i] = original;
            const auto numeric = (high - low) / (2 * eps);
            const double actual = grad[i];
            const double scale = std::max(std::abs(numeric), std::abs(actual));
            const double error = scale == 0 ? 0 : std::abs(numeric - actual) / scale;
            if (!(error <= 1e-4)) {
                std::fprintf(stderr, "%s %s[%zu] actual %.12g numeric %.12g relative %.5g\n",
                             label, name, i, actual, numeric, error);
                std::abort();
            }
            worst = std::max(worst, error);
        }
        std::printf("%s %s max relative error %.4g\n", label, name, worst);
    };
    check("dA", ref.a, f.da);
    check("dB", ref.b, f.db);
    check("dx", ref.x, f.dx);
}

int main() {
    verify<double>("FP64");
    verify<float>("FP32");
    verify<BFloat16>("BF16");
}
