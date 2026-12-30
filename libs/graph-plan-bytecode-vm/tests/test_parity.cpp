#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace parity_test {
using namespace graph_plan_bytecode_vm;

bool add_inputs(const DispatchInvocation& invocation, void*) noexcept {
    if (invocation.inputs.size() != 2 || invocation.outputs.size() != 1) {
        return false;
    }
    const TensorBinding left = invocation.inputs[0];
    const TensorBinding right = invocation.inputs[1];
    const TensorBinding output = invocation.outputs[0];
    const unsigned int sum = std::to_integer<unsigned int>(invocation.memory[left.byte_offset]) +
                             std::to_integer<unsigned int>(invocation.memory[right.byte_offset]);
    invocation.memory[output.byte_offset] = static_cast<std::byte>(sum & 0xffu);
    return output.tensor_id == 3;
}
}  // namespace parity_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    constexpr std::uint32_t inputs[] = {1, 2};
    constexpr std::uint32_t outputs[] = {3};
    const TensorSlot slots[] = {{1, 0, 1}, {2, 1, 1}, {3, 2, 1}};
    const DispatchDesc dispatches[] = {
        {10, 20, 0, inputs, outputs},
        {11, 21, 0, inputs, outputs},
    };
    const CompileResult compiled = compile_plan(PlanView{3, slots, dispatches});
    require(static_cast<bool>(compiled), "parity fixture compiles");

    for (unsigned int seed = 1; seed <= 31; ++seed) {
        std::array<std::byte, 3> memory{};
        memory[0] = static_cast<std::byte>((seed * 13u) & 0xffu);
        memory[1] = static_cast<std::byte>((seed * 29u) & 0xffu);
        const unsigned int expected = (((seed * 13u) & 0xffu) +
                                       ((seed * 29u) & 0xffu)) & 0xffu;
        const ExecuteResult result = execute(compiled.plan.bytes(), memory.data(), memory.size(),
                                             parity_test::add_inputs);
        require(result.status == ExecuteStatus::completed, "parity execution completes");
        require(std::to_integer<unsigned int>(memory[2]) == expected,
                "repeated dispatches match deterministic reference");
    }
    return 0;
}
