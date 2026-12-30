#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>

namespace edge_cases_test {
using namespace graph_plan_bytecode_vm;

struct State { std::uint32_t calls = 0; };
bool count_calls(const DispatchInvocation& invocation, void* opaque) noexcept {
    auto* state = static_cast<State*>(opaque);
    ++state->calls;
    return invocation.inputs.size() == 0 && invocation.outputs.size() == 0 &&
           invocation.flags == 0xA5 && invocation.operator_id == 0xffffffffu;
}
bool reject_once(const DispatchInvocation&, void*) noexcept { return false; }
}  // namespace edge_cases_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    const DispatchDesc dispatches[] = {{0xffffffffu, 0, 0xA5, {}, {}}};
    const CompileResult compiled = compile_plan(PlanView{0, {}, dispatches});
    require(static_cast<bool>(compiled), "zero-binding dispatch compiles");
    edge_cases_test::State state{};
    const ExecuteResult done = execute(compiled.plan.bytes(), nullptr, 0,
                                       edge_cases_test::count_calls, &state);
    require(done.status == ExecuteStatus::completed && state.calls == 1,
            "zero-memory dispatch executes");

    const ExecuteResult missing = execute(compiled.plan.bytes(), nullptr, 0, nullptr);
    require(missing.status == ExecuteStatus::callback_missing, "missing callback is reported");
    const ExecuteResult failed = execute(compiled.plan.bytes(), nullptr, 0,
                                         edge_cases_test::reject_once);
    require(failed.status == ExecuteStatus::callback_failed && failed.instructions_executed == 1,
            "callback failure is reported with progress");

    const CompileOptions one_instruction{0, 10};
    require(compile_plan(PlanView{0, {}, dispatches}, one_instruction).status ==
                CompileStatus::too_many_instructions,
            "instruction limit is enforced");
    return 0;
}
