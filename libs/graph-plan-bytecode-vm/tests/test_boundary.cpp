#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace boundary_test {
using namespace graph_plan_bytecode_vm;
bool inspect_count(const DispatchInvocation& invocation, void* opaque) noexcept {
    auto* observed = static_cast<std::uint32_t*>(opaque);
    *observed = invocation.inputs.size();
    return true;
}
}  // namespace boundary_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    const TensorSlot edge_slot[] = {{99, std::numeric_limits<std::uint32_t>::max() - 3u, 3}};
    const DispatchDesc no_bindings[] = {{1, 1, 0, {}, {}}};
    const CompileResult edge = compile_plan(
        PlanView{std::numeric_limits<std::uint32_t>::max(), edge_slot, no_bindings});
    require(static_cast<bool>(edge), "maximum representable memory range compiles");
    BytecodeInfo edge_info{};
    require(inspect_bytecode(edge.plan.bytes(), edge_info) == BytecodeStatus::ok,
            "maximum memory range validates");

    std::vector<std::uint32_t> max_inputs(65'535, 7);
    const TensorSlot slot[] = {{7, 0, 1}};
    const DispatchDesc maximum[] = {{2, 3, 0, max_inputs, {}}};
    const CompileResult max_plan = compile_plan(PlanView{1, slot, maximum});
    require(static_cast<bool>(max_plan), "uint16 binding count compiles");
    std::byte memory[1]{};
    std::uint32_t observed = 0;
    const ExecuteResult result = execute(max_plan.plan.bytes(), memory, 1,
                                         boundary_test::inspect_count, &observed);
    require(result.status == ExecuteStatus::completed && observed == 65'535,
            "maximum binding count reaches callback");

    max_inputs.push_back(7);
    const DispatchDesc too_many[] = {{2, 3, 0, max_inputs, {}}};
    require(compile_plan(PlanView{1, slot, too_many}).status == CompileStatus::invalid_dispatch,
            "binding count beyond uint16 is rejected");
    return 0;
}
