#include "support.hpp"

int main() {
    for (auto shape : {lora::Shape{23, 13, 9}, {5, 17, 5}, {12, 3, 3}, {2, 4, 2}, {5, 5, 5}}) {
        test::Data<double> data(shape.rows, shape.cols, {1, 3, 2});
        data.inputs[0].alpha = -2.5;
        data.inputs[2].alpha = 0.25;
        const std::array weights{0.35, -1.25, 0.75};
        lora::Workspace<double> work(shape, data.inputs);
        test::Vector dense(shape.rows * shape.cols), oracle(dense.size());
        work.delta(data.inputs, dense, weights);
        for (std::size_t k = 0; k < data.inputs.size(); ++k) {
            const auto& x = data.inputs[k];
            auto term = test::multiply({shape.rows, shape.cols, x.rank}, data.a[k], data.b[k]);
            for (std::size_t i = 0; i < oracle.size(); ++i)
                oracle[i] += weights[k] * x.alpha / double(x.rank) * term[i];
        }
        test::Result<double> result(shape, work, data.inputs, weights);
        CHECK(test::error(oracle, dense) < 2e-15);
        CHECK(test::error(oracle, result.reconstructed) < 2e-13);
        CHECK(std::abs(test::norm(oracle) - result.report.delta_norm) < 1e-11);
        CHECK(result.report.explained_energy > 1 - 1e-13);
        if (shape.rank_out > 6)
            CHECK(result.a[6 * shape.cols] == 0 && result.b[6] == 0);
    }

    const lora::Shape s{29, 51, 4};
    test::Data<float> data(s.rows, s.cols, {4, 4, 4});
    data.inputs[1] = data.inputs[2] = data.inputs[0];
    const auto oracle = test::multiply(s, data.a[0], data.b[0]);
    for (auto method : {lora::Method::Linear, lora::Method::TIES, lora::Method::SLERP, lora::Method::DARE}) {
        lora::Options config{method};
        config.keep_fraction = 1;
        config.drop_probability = 0;
        lora::Workspace<float> work(s, data.inputs, config);
        test::Result<float> result(s, work, data.inputs);
        CHECK(test::error(oracle, result.reconstructed) <= 1e-5);
    }
    test::Data<float> large(4096, 4096, {4, 4, 4});
    lora::Workspace<float> compact({4096, 4096, 4}, large.inputs);
    CHECK(compact.scratch_bytes() < 2 * 1024 * 1024);
    std::vector<float> a(4 * 4096), b(a.size());
    CHECK(compact.merge(large.inputs, a, b).explained_energy > 0.5);
}
