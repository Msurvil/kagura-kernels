#include "support.hpp"

using namespace test;

void verify(Distribution& data, dora::LossOptions options) {
    constexpr double h = 2e-5;
    const auto loss = data.evaluate(options);
    const auto analytic = data.gradient;
    close(std::accumulate(analytic.begin(), analytic.end(), 0.0), 0.0);
    for (std::size_t i = 0; i < analytic.size(); ++i) {
        const double saved = data.logits[i];
        data.logits[i] = saved + h;
        const auto plus = data.evaluate(options).total;
        data.logits[i] = saved - h;
        const auto minus = data.evaluate(options).total;
        data.logits[i] = saved;
        close(analytic[i], (plus - minus) / (2 * h), 2e-9);
    }
    for (auto& x : data.logits) x += 800.0;
    close(data.evaluate(options).total, loss.total, 1e-12);
    for (std::size_t i = 0; i < analytic.size(); ++i)
        close(data.gradient[i], analytic[i], 1e-12);
}

int main() {
    Distribution sparse(83, 64);
    verify(sparse, {0.6, 1.0, 0.0});
    verify(sparse, {2.5, 0.0, 1.0});
    verify(sparse, {1.7, 0.8, 0.45});
    Distribution dense(11, 11);
    verify(dense, {1.25, 0.4, 1.2});
    Distribution no_teacher_tail(9, 2);
    no_teacher_tail.probabilities = {1, 0};
    no_teacher_tail.tail = 0.0;
    verify(no_teacher_tail, {1.0, 1.0, 1.0});
    Distribution all_teacher_tail(17, 3);
    all_teacher_tail.probabilities = {0, 0, 0};
    all_teacher_tail.tail = 1.0;
    verify(all_teacher_tail, {2.0, 0.7, 1.1});
}
