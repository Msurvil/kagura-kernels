#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace compile_execute_test {
using namespace graph_plan_bytecode_vm;

struct State {
    std::uint32_t calls = 0;
    std::uint64_t id_sum = 0;
};

bool dispatch(const DispatchInvocation& invocation, void* opaque) noexcept {
    auto* state = static_cast<State*>(opaque);
    ++state->calls;
    state->id_sum += invocation.operator_id + invocation.kernel_id;
    if (invocation.inputs.size() != 1 || invocation.outputs.size() != 1) {
        return false;
    }
    const TensorBinding input = invocation.inputs[0];
    const TensorBinding output = invocation.outputs[0];
    if (input.tensor_id != 1 || output.tensor_id != 2 ||
        input.byte_offset != 0 || output.byte_offset != 4) {
        return false;
    }
    invocation.memory[output.byte_offset] =
        static_cast<std::byte>(std::to_integer<unsigned int>(invocation.memory[input.byte_offset]) + 1u);
    return true;
}
}  // namespace compile_execute_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    constexpr std::uint32_t input_ids[] = {1};
    constexpr std::uint32_t output_ids[] = {2};
    const TensorSlot slots[] = {{1, 0, 4}, {2, 4, 4}};
    const DispatchDesc dispatches[] = {
        {7, 11, 3, input_ids, output_ids},
        {13, 17, 5, input_ids, output_ids},
    };
    const PlanView view{8, slots, dispatches};
    const CompileResult compiled = compile_plan(view);
    require(compiled.status == CompileStatus::ok, "basic plan compiles");

    BytecodeInfo info{};
    require(inspect_bytecode(compiled.plan.bytes(), info) == BytecodeStatus::ok,
            "compiled bytecode validates");
    require(info.instruction_count == 2 && info.dispatch_count == 2,
            "instruction counts are recorded");
    require(info.binding_count == 4 && info.memory_size_bytes == 8,
            "binding and memory metadata are recorded");

    std::array<std::byte, 8> memory{};
    memory[0] = static_cast<std::byte>(9);
    compile_execute_test::State state{};
    const ExecuteResult executed = execute(compiled.plan.bytes(), memory.data(), memory.size(),
                                           compile_execute_test::dispatch, &state);
    require(executed.status == ExecuteStatus::completed, "execution completes");
    require(executed.instructions_executed == 2 && executed.dispatches_executed == 2,
            "execution counts are reported");
    require(state.calls == 2 && state.id_sum == 48, "callback receives dispatch metadata");
    require(std::to_integer<unsigned int>(memory[4]) == 10, "callback can write planned memory");
    return 0;
}
