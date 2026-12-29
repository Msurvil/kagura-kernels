#include "check.hpp"

#include <array>
#include <limits>

using namespace mixed_kld;

int main() {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    const std::array<float, 2> a{0, 1};
    const std::array<float, 3> b{0, 1, 2};
    std::array<double, 3> output{};
    THROWS(std::invalid_argument, Evaluator(0));
    THROWS(std::length_error, Evaluator(maximum));
    THROWS(std::invalid_argument, log_softmax({}, {}));
    THROWS(std::invalid_argument, log_softmax(a, output));
    THROWS(std::invalid_argument, Evaluator(1, static_cast<Backend>(100)));
    if (!avx2_available()) {
        THROWS(std::runtime_error, Evaluator(4, Backend::avx2));
        THROWS(std::runtime_error, log_softmax(b, output, Backend::avx2));
    }
    Evaluator evaluator(2);
    CHECK(evaluator.capacity() == 2);
    THROWS(std::invalid_argument, evaluator.evaluate({}, {}, {}, 0));
    THROWS(std::invalid_argument, evaluator.evaluate(b, b, b, 0));
    THROWS(std::invalid_argument, evaluator.evaluate(a, b, a, 0));
    THROWS(std::invalid_argument, evaluator.evaluate(a, a, b, 0));
    THROWS(std::out_of_range, evaluator.evaluate(a, a, a, 2));
    THROWS(std::out_of_range, evaluator.evaluate(a, a, a, maximum));

    THROWS(std::invalid_argument, DualTeacherGate(2, 0));
    THROWS(std::length_error, DualTeacherGate(2, maximum));
    GateConfig config;
    config.reservoir_size = 0;
    THROWS(std::invalid_argument, DualTeacherGate(2, 1, config));
    config.reservoir_size = 1;
    config.fp_kl.p95 = {0.1, 0.01};
    THROWS(std::invalid_argument, DualTeacherGate(2, 1, config));
    config.fp_kl.p95 = {};
    config.mid_kl.maximum.warn_above = std::numeric_limits<double>::quiet_NaN();
    THROWS(std::invalid_argument, DualTeacherGate(2, 1, config));
    config.mid_kl.maximum = {};
    config.mid_flip_rate = {0.1, 1.1};
    THROWS(std::invalid_argument, DualTeacherGate(2, 1, config));
    config.mid_flip_rate = {};
    DualTeacherGate gate(3, 1, config);
    THROWS(std::out_of_range, gate.stage_summary(1));
    THROWS(std::out_of_range, gate.observe(maximum, a, a, a, 0));
    THROWS(std::out_of_range, gate.observe(0, a, a, a, 2));
    THROWS(std::invalid_argument, gate.observe(0, b, b, a, 0));
    CHECK(!gate.summary());
    gate.observe(0, a, a, a, 1);
    gate.observe(0, b, b, b, 2);
    CHECK(gate.summary()->count == 2 && gate.summary()->fp.forward_kl.p95 == 0);
}
