#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cstdint>

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    constexpr std::uint32_t input_ids[] = {4, 9};
    constexpr std::uint32_t output_ids[] = {12};
    const TensorSlot slots[] = {{4, 0, 16}, {9, 16, 16}, {12, 32, 16}};
    const DispatchDesc dispatches[] = {{3, 5, 7, input_ids, output_ids}};
    const PlanView view{48, slots, dispatches};
    const CompileResult first = compile_plan(view);
    const CompileResult second = compile_plan(view);
    require(static_cast<bool>(first) && static_cast<bool>(second), "determinism fixtures compile");
    require(first.plan.bytes().size() == second.plan.bytes().size(), "bytecode sizes match");
    require(std::equal(first.plan.bytes().begin(), first.plan.bytes().end(),
                       second.plan.bytes().begin()), "bytecode bytes are deterministic");

    BytecodeInfo first_info{};
    BytecodeInfo second_info{};
    require(inspect_bytecode(first.plan.bytes(), first_info) == BytecodeStatus::ok,
            "first fingerprint validates");
    require(inspect_bytecode(second.plan.bytes(), second_info) == BytecodeStatus::ok,
            "second fingerprint validates");
    require(first_info.fingerprint == second_info.fingerprint && first_info.fingerprint != 0,
            "fingerprints are deterministic");

    const DispatchDesc changed[] = {{3, 5, 8, input_ids, output_ids}};
    const CompileResult changed_plan = compile_plan(PlanView{48, slots, changed});
    BytecodeInfo changed_info{};
    require(inspect_bytecode(changed_plan.plan.bytes(), changed_info) == BytecodeStatus::ok,
            "changed plan validates");
    require(changed_info.fingerprint != first_info.fingerprint, "plan change changes fingerprint");
    return 0;
}
