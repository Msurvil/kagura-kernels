#include "support.hpp"

namespace {
void round_trip(lora::Shape shape, const test::Vector& matrix) {
    auto eye = test::identity(shape.rows);
    lora::Adapter<double> x{matrix, eye, shape.rows, double(shape.rows)};
    const std::array inputs{x, x};
    lora::Options options{lora::Method::DARE};
    options.drop_probability = 0;
    lora::Workspace<double> work(shape, inputs, options);
    test::Result<double> result(shape, work, inputs);
    const double reference = test::norm(matrix);
    CHECK(test::error(matrix, result.reconstructed) < 5e-13);
    CHECK(std::abs(result.report.delta_norm - reference) <= 1e-13 * reference);
    CHECK(std::abs(result.report.output_norm - reference) <= 1e-13 * reference);
    CHECK(std::abs(result.report.explained_energy - 1) < 1e-13);
}
} // namespace

int main() {
    ::round_trip({1, 1, 1}, {-9});
    ::round_trip({2, 4, 2}, {0,0,0,0, 0,0,0,0});
    ::round_trip({4, 4, 4}, {0,2,0,0, 0,3,4,0, 0,0,0,8, 0,0,0,0});
    ::round_trip({3, 3, 3}, {1,1,0, 0,2,4, 0,0,0});
    ::round_trip({4, 3, 3}, {1,2,3, 2,4,6, 3,6,9, 0,0,0});
    ::round_trip({3, 2, 2}, {1e-210,3e-210,2e-210,4e-210,5e-210,0});
    ::round_trip({2, 3, 2}, {1e206,3e206,2e206,4e206,5e206,0});
    // A well-separated second block must converge even if its squares underflow.
    ::round_trip({3, 3, 3}, {1,0,0, 0,1e-200,2e-200, 0,0,1e-200});
    test::Sequence seq;
    for (std::size_t h = 1; h <= 31; ++h) {
        const std::size_t w = (h * 23) % 37 + 1;
        test::Vector x(h * w);
        for (double& v : x) v = seq.next();
        ::round_trip({h, w, std::min(h, w)}, x);
    }

    // A rotated 3-4-5 example with singular values 5, 2 and 1.
    const test::Vector x{3,4,0, -1.6,1.2,0, 0,0,-1};
    const test::Vector eye = test::identity(3);
    const lora::Adapter<double> adapter{x, eye, 3, 3};
    const std::array inputs{adapter, adapter};
    for (auto method : {lora::Method::Linear, lora::Method::TIES}) {
        for (std::size_t r : {1, 2}) {
            lora::Options config{method};
            config.keep_fraction = 1;
            const lora::Shape s{3, 3, r};
            lora::Workspace<double> work(s, inputs, config);
            test::Result<double> result(s, work, inputs);
            auto expected = x;
            std::fill(expected.begin() + 3 * r, expected.end(), 0.0);
            CHECK(test::error(expected, result.reconstructed) < 1e-13);
            const double ratio = std::sqrt((r == 1 ? 25 : 29) / 30.0);
            CHECK(std::abs(result.report.explained_energy - ratio) < 1e-13);
        }
    }
}
