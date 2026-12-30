#include "support.hpp"

int main() {
    lora::Options options{lora::Method::TIES};
    options.keep_fraction = 1;
    options.solver = lora::Solver::Randomized;
    options.oversampling = 3;
    for (auto s : {lora::Shape{51, 32, 4}, {39, 65, 4}}) {
        test::Data<double> data(s.rows, s.cols, {4, 4});
        data.inputs[1] = data.inputs[0];
        lora::Workspace<double> work(s, data.inputs, options);
        test::Result<double> result(s, work, data.inputs);
        CHECK(test::error(test::multiply(s, data.a.front(), data.b.front()), result.reconstructed) < 1e-13);
        CHECK(std::abs(result.report.explained_energy - 1) < 1e-13);
    }

    constexpr lora::Shape s{63, 49, 6};
    test::Data<double> data(s.rows, s.cols, {8, 10, 11});
    options.keep_fraction = 0.7;
    options.power_iterations = 0;
    lora::Workspace<double> first(s, data.inputs, options);
    test::Result<double> quick(s, first, data.inputs);
    options.power_iterations = 4;
    lora::Workspace<double> second(s, data.inputs, options);
    test::Result<double> refined(s, second, data.inputs), repeat(s, second, data.inputs);
    CHECK(refined.a == repeat.a && refined.b == repeat.b);
    CHECK(refined.report.explained_energy > quick.report.explained_energy);
    test::Vector delta(s.rows * s.cols);
    second.delta(data.inputs, delta);
    const double energy = refined.report.explained_energy;
    CHECK(std::abs(energy - test::norm(refined.reconstructed) / test::norm(delta)) < 1e-13);
    CHECK(std::abs(test::error(delta, refined.reconstructed) - std::sqrt(1 - energy * energy)) < 1e-13);
    options.solver = lora::Solver::Exact;
    lora::Workspace<double> full(s, data.inputs, options);
    test::Result<double> optimum(s, full, data.inputs);
    CHECK(energy <= optimum.report.explained_energy + 1e-13);
    CHECK(energy >= optimum.report.explained_energy * 0.98);
}
