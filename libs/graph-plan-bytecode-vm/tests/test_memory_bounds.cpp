#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace memory_bounds_test {
using namespace graph_plan_bytecode_vm;
bool accept(const DispatchInvocation&, void*) noexcept { return true; }
std::vector<std::byte> copy_bytes(const CompiledPlan& plan) {
    const auto view = plan.bytes();
    return std::vector<std::byte>(view.begin(), view.end());
}
}  // namespace memory_bounds_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    const TensorSlot outside[] = {{1, 8, 4}};
    const DispatchDesc no_bindings[] = {{1, 1, 0, {}, {}}};
    require(compile_plan(PlanView{10, outside, no_bindings}).status ==
                CompileStatus::memory_range_overflow,
            "out-of-range tensor is rejected");

    const TensorSlot duplicate[] = {{1, 0, 1}, {1, 1, 1}};
    require(compile_plan(PlanView{2, duplicate, no_bindings}).status ==
                CompileStatus::duplicate_tensor_id,
            "duplicate tensor id is rejected");

    constexpr std::uint32_t unknown_id[] = {7};
    const DispatchDesc unknown[] = {{1, 1, 0, unknown_id, {}}};
    const TensorSlot known[] = {{1, 0, 1}};
    require(compile_plan(PlanView{1, known, unknown}).status ==
                CompileStatus::unknown_tensor_id,
            "unknown tensor reference is rejected");

    const DispatchDesc bound[] = {{1, 1, 0, unknown_id, {}}};
    const TensorSlot slot[] = {{7, 0, 1}};
    const CompileResult compiled = compile_plan(PlanView{1, slot, bound});
    require(static_cast<bool>(compiled), "runtime bounds fixture compiles");
    std::vector<std::byte> corrupted = memory_bounds_test::copy_bytes(compiled.plan);
    corrupted[72 + 4] = static_cast<std::byte>(2);
    BytecodeInfo corrupted_info{};
    require(inspect_bytecode(corrupted, corrupted_info) == BytecodeStatus::bad_layout,
            "binding outside planned memory is rejected");
    const ExecuteResult too_small = execute(compiled.plan.bytes(), nullptr, 0,
                                            memory_bounds_test::accept);
    require(too_small.status == ExecuteStatus::invalid_bytecode,
            "insufficient runtime memory is rejected");
    return 0;
}
