#include "graph_plan_bytecode_vm/bytecode_vm.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace graph_plan_bytecode_vm_bench {
using namespace graph_plan_bytecode_vm;

struct State {
    std::uint64_t checksum = 0;
};

bool dispatch(const DispatchInvocation& invocation, void* opaque) noexcept {
    auto* state = static_cast<State*>(opaque);
    state->checksum = (state->checksum * 1'315'423'911ull) ^
                      (static_cast<std::uint64_t>(invocation.operator_id) << 1u) ^
                      invocation.kernel_id;
    return true;
}

std::uint32_t next_seed(std::uint32_t& seed) noexcept {
    seed ^= seed << 13u;
    seed ^= seed >> 17u;
    seed ^= seed << 5u;
    return seed;
}
}  // namespace graph_plan_bytecode_vm_bench

int main() {
    using namespace graph_plan_bytecode_vm;
    constexpr std::uint32_t operation_count = 4096;
    constexpr std::uint32_t repetitions = 4096;
    std::uint32_t seed = 0x5eeda11u;
    std::vector<DispatchDesc> dispatches;
    dispatches.reserve(operation_count);
    for (std::uint32_t index = 0; index < operation_count; ++index) {
        dispatches.push_back(DispatchDesc{graph_plan_bytecode_vm_bench::next_seed(seed),
                                          graph_plan_bytecode_vm_bench::next_seed(seed),
                                          static_cast<std::uint8_t>(index & 7u), {}, {}});
    }
    const CompileResult compiled = compile_plan(PlanView{0, {}, dispatches});
    if (!compiled) {
        std::cerr << "compile failed: " << compile_status_name(compiled.status) << '\n';
        return 1;
    }

    graph_plan_bytecode_vm_bench::State state{};
    for (int warmup = 0; warmup < 3; ++warmup) {
        const ExecuteResult result = execute(compiled.plan.bytes(), nullptr, 0,
                                             graph_plan_bytecode_vm_bench::dispatch, &state);
        if (result.status != ExecuteStatus::completed) {
            std::cerr << "warmup failed\n";
            return 1;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    std::uint64_t executed = 0;
    for (std::uint32_t repetition = 0; repetition < repetitions; ++repetition) {
        const ExecuteResult result = execute(compiled.plan.bytes(), nullptr, 0,
                                             graph_plan_bytecode_vm_bench::dispatch, &state);
        if (result.status != ExecuteStatus::completed) {
            std::cerr << "benchmark execution failed\n";
            return 1;
        }
        executed += result.dispatches_executed;
    }
    const auto finish = std::chrono::steady_clock::now();
    const std::uint64_t elapsed_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(finish - start).count());
    const double ns_per_op = static_cast<double>(elapsed_ns) / static_cast<double>(executed);
    const double throughput_mops =
        static_cast<double>(executed) / static_cast<double>(elapsed_ns) * 1'000.0;

    std::cout << "dispatches=" << executed
              << " elapsed_ns=" << elapsed_ns
              << " ns_per_op=" << std::fixed << std::setprecision(2) << ns_per_op
              << " throughput_mops=" << std::fixed << std::setprecision(2) << throughput_mops
              << " checksum=" << state.checksum << '\n';
    return ns_per_op < 20.0 ? 0 : 2;
}
