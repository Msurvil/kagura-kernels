#include "support.hpp"

namespace {
template<lora::Real T>
void compare(lora::Shape shape, lora::Options options, const test::Vector& oracle) {
    test::Data<T> data(shape.rows, shape.cols, {2, 3, 1});
    std::vector<T> x(oracle.size()), y(x.size());
    options.backend = lora::Backend::Scalar;
    lora::Workspace<T> reference(shape, data.inputs, options);
    reference.delta(data.inputs, x);
    test::Result<T> scalar(shape, reference, data.inputs);
    options.backend = lora::avx2_available() ? lora::Backend::AVX2 : lora::Backend::Automatic;
    lora::Workspace<T> fast(shape, data.inputs, options);
    CHECK(fast.backend() == (lora::avx2_available() ? lora::Backend::AVX2 : lora::Backend::Scalar));
    fast.delta(data.inputs, y);
    test::Result<T> vectorized(shape, fast, data.inputs);
    const double eps = sizeof(T) == 4 ? 2e-6 : 3e-12;
    CHECK(test::error(oracle, x) < eps);
    CHECK(test::error(x, y) < eps);
    CHECK(test::error(scalar.reconstructed, vectorized.reconstructed) < eps);
    CHECK(std::abs(scalar.report.explained_energy - vectorized.report.explained_energy) < eps);
    CHECK(std::abs(test::norm(y) - vectorized.report.delta_norm) < eps * test::norm(y));
    CHECK(std::abs(test::norm(vectorized.reconstructed) - vectorized.report.output_norm)
          < eps * test::norm(y));
}
} // namespace

int main() {
    for (std::size_t cols = 8; cols <= 17; ++cols) {
        lora::Shape shape{19, cols, 3};
        test::Data<double> data(19, cols, {2, 3, 1});
        for (auto method : {lora::Method::Linear, lora::Method::TIES,
                            lora::Method::DARE, lora::Method::SLERP}) {
            lora::Options config{method, lora::Backend::Scalar};
            config.keep_fraction = 0.6;
            config.drop_probability = 0.3;
            config.t = 0.37;
            test::Vector oracle(shape.rows * cols);
            lora::Workspace<double> gold(shape, data.inputs, config);
            gold.delta(data.inputs, oracle);
            for (auto solver : {lora::Solver::Exact, lora::Solver::Randomized}) {
                config.solver = solver;
                config.oversampling = 1;
                config.power_iterations = 1;
                ::compare<float>(shape, config, oracle);
                ::compare<double>(shape, config, oracle);
            }
        }
    }
}
