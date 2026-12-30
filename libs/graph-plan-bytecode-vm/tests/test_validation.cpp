#include "graph_plan_bytecode_vm/bytecode_vm.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace validation_test {
using namespace graph_plan_bytecode_vm;

bool accept(const DispatchInvocation&, void*) noexcept { return true; }

std::vector<std::byte> copy_bytes(const CompiledPlan& plan) {
    const auto view = plan.bytes();
    return std::vector<std::byte>(view.begin(), view.end());
}
}  // namespace validation_test

int main() {
    using namespace graph_plan_bytecode_vm;
    using gpvm_test_support::require;

    const DispatchDesc dispatches[] = {{1, 2, 0, {}, {}}};
    const CompileResult compiled = compile_plan(PlanView{0, {}, dispatches});
    require(static_cast<bool>(compiled), "validation fixture compiles");

    BytecodeInfo info{};
    require(inspect_bytecode(compiled.plan.bytes(), info) == BytecodeStatus::ok,
            "valid bytecode is accepted");
    const auto bytes = compiled.plan.bytes();
    require(inspect_bytecode(bytes.first(10), info) == BytecodeStatus::truncated,
            "truncated bytecode is rejected");

    std::vector<std::byte> bad_magic = validation_test::copy_bytes(compiled.plan);
    bad_magic[0] = static_cast<std::byte>(0);
    require(inspect_bytecode(bad_magic, info) == BytecodeStatus::bad_magic,
            "bad magic is reported");

    std::vector<std::byte> bad_version = validation_test::copy_bytes(compiled.plan);
    bad_version[4] = static_cast<std::byte>(2);
    require(inspect_bytecode(bad_version, info) == BytecodeStatus::unsupported_version,
            "unsupported version is reported");

    std::vector<std::byte> bad_opcode = validation_test::copy_bytes(compiled.plan);
    bad_opcode[48] = static_cast<std::byte>(99);
    require(inspect_bytecode(bad_opcode, info) == BytecodeStatus::unknown_opcode,
            "unknown opcode is reported");
    const ExecuteResult invalid = execute(bad_opcode, nullptr, 0, validation_test::accept);
    require(invalid.status == ExecuteStatus::invalid_bytecode,
            "execution rejects unknown opcode");
    return 0;
}
