#include "checks.hpp"

#include <limits>
#include <new>

namespace test {

void invalid(const ps::Layer& layer, ps::Status expected) {
    ps::Workspace workspace(1);
    CHECK(layer.status() == expected);
    CHECK(layer.costs().empty());
    CHECK(layer.threshold(1).status == expected);
    CHECK(layer.greedy().status == expected);
    CHECK(layer.optimal(workspace).status == expected);
    CHECK(layer.evaluate({}).status == expected);
}

} // namespace test

int main() {
    constexpr std::array fields{
        &ps::Hardware::ddr_gbps, &ps::Hardware::cpu_gbps, &ps::Hardware::pcie_gbps,
        &ps::Hardware::gpu_gbps, &ps::Hardware::cpu_tflops, &ps::Hardware::gpu_tflops,
        &ps::Hardware::bytes_per_weight
    };
    constexpr std::array bad{0.0, -1.0, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()};
    for (const auto field : fields) {
        for (const double value : bad) {
            ps::Hardware hw;
            hw.*field = value;
            ::test::invalid(ps::Layer({}, hw), ps::Status::invalid_hardware);
        }
    }
    ps::Hardware hw;
    hw.quantum_ns = 0;
    ::test::invalid(ps::Layer({}, hw), ps::Status::invalid_hardware);
    const std::array<ps::Expert, ps::max_experts + 1> too_many{};
    ::test::invalid(ps::Layer(too_many), ps::Status::too_many_experts);
    std::array<ps::Expert, 2> pair{{{1, 1, 10}, {1, 256, 20}}};
    ::test::invalid(ps::Layer(pair), ps::Status::duplicate_id);
    for (const ps::Expert expert : std::array<ps::Expert, 3>{{{2, 0, 20}, {2, 257, 20}, {2, 3, 0}}}) {
        pair[1] = expert;
        ::test::invalid(ps::Layer(pair), ps::Status::invalid_expert);
    }
    pair[1] = {2, 1, 10};
    const ps::Layer layer(pair);
    CHECK(layer.evaluate(std::array{2u, 2u}).status == ps::Status::invalid_partition);
    CHECK(layer.evaluate(std::array{1u, 2u, 3u}).status == ps::Status::invalid_partition);
    CHECK(layer.evaluate(std::array{0u}).status == ps::Status::invalid_partition);
    CHECK(layer.evaluate(std::array{3u}).status == ps::Status::invalid_partition);

    hw = {};
    hw.cpu_tflops = std::numeric_limits<double>::min();
    ::test::invalid(ps::Layer(pair, hw), ps::Status::cost_overflow);
    pair[1].weight_bytes = std::numeric_limits<std::uint64_t>::max();
    ::test::invalid(ps::Layer(pair), ps::Status::cost_overflow);
    hw = {1e16, 1e16, 1e16, 1e16, 1e16, 1e16, 2, 1};
    CHECK(ps::Layer(std::span{pair}.last(1), hw).status() == ps::Status::ok);
    ::test::invalid(ps::Layer(pair, hw), ps::Status::cost_overflow);

    bool rejected = false;
    try {
        const ps::Workspace excessive(std::numeric_limits<std::size_t>::max());
    } catch (const std::bad_array_new_length&) {
        rejected = true;
    }
    CHECK(rejected);
}
