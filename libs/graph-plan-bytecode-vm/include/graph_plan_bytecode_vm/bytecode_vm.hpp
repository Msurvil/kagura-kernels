#ifndef GRAPH_PLAN_BYTECODE_VM_BYTECODE_VM_HPP
#define GRAPH_PLAN_BYTECODE_VM_BYTECODE_VM_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace graph_plan_bytecode_vm {

enum class CompileStatus : std::uint8_t {
    ok = 0,
    invalid_plan,
    duplicate_tensor_id,
    unknown_tensor_id,
    memory_range_overflow,
    invalid_dispatch,
    too_many_instructions,
    too_many_bindings,
    bytecode_too_large,
    allocation_failure
};

struct TensorSlot {
    std::uint32_t tensor_id = 0;
    std::uint32_t byte_offset = 0;
    std::uint32_t byte_size = 0;
};

struct DispatchDesc {
    std::uint32_t operator_id = 0;
    std::uint32_t kernel_id = 0;
    std::uint8_t flags = 0;
    std::span<const std::uint32_t> inputs{};
    std::span<const std::uint32_t> outputs{};
};

struct PlanView {
    std::uint32_t memory_size_bytes = 0;
    std::span<const TensorSlot> tensors{};
    std::span<const DispatchDesc> dispatches{};
};

struct CompileOptions {
    std::uint32_t max_instructions = 1'000'000;
    std::uint32_t max_bindings = 4'000'000;
};

class CompiledPlan {
public:
    CompiledPlan() = default;
    explicit CompiledPlan(std::vector<std::byte>&& bytes) noexcept;

    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

private:
    std::vector<std::byte> bytes_{};
};

struct CompileResult {
    CompileStatus status = CompileStatus::invalid_plan;
    CompiledPlan plan{};

    [[nodiscard]] explicit operator bool() const noexcept {
        return status == CompileStatus::ok;
    }
};

[[nodiscard]] CompileResult compile_plan(const PlanView& plan,
                                         const CompileOptions& options = {});

struct TensorBinding {
    std::uint32_t tensor_id = 0;
    std::uint32_t byte_offset = 0;
    std::uint32_t byte_size = 0;
};

class BindingRange {
public:
    BindingRange() noexcept = default;

    [[nodiscard]] std::uint32_t size() const noexcept;
    [[nodiscard]] TensorBinding operator[](std::uint32_t index) const noexcept;
    BindingRange(const std::byte* data, std::uint32_t count) noexcept;

private:
    friend struct DispatchInvocation;

    const std::byte* data_ = nullptr;
    std::uint32_t count_ = 0;
};

struct DispatchInvocation {
    std::byte* memory = nullptr;
    std::uint32_t memory_size = 0;
    std::uint32_t operator_id = 0;
    std::uint32_t kernel_id = 0;
    std::uint8_t flags = 0;
    BindingRange inputs{};
    BindingRange outputs{};
};

using DispatchCallback = bool (*)(const DispatchInvocation&, void*) noexcept;

enum class BytecodeStatus : std::uint8_t {
    ok = 0,
    truncated,
    bad_magic,
    unsupported_version,
    bad_layout,
    unknown_opcode
};

struct BytecodeInfo {
    std::uint32_t instruction_count = 0;
    std::uint32_t dispatch_count = 0;
    std::uint32_t binding_count = 0;
    std::uint32_t memory_size_bytes = 0;
    std::uint32_t byte_size = 0;
    std::uint64_t fingerprint = 0;
};

[[nodiscard]] BytecodeStatus inspect_bytecode(std::span<const std::byte> bytecode,
                                              BytecodeInfo& info) noexcept;

enum class ExecuteStatus : std::uint8_t {
    completed = 0,
    invalid_bytecode,
    callback_missing,
    callback_failed
};

struct ExecuteResult {
    ExecuteStatus status = ExecuteStatus::invalid_bytecode;
    std::uint32_t instructions_executed = 0;
    std::uint32_t dispatches_executed = 0;
};

[[nodiscard]] ExecuteResult execute(std::span<const std::byte> bytecode,
                                    std::byte* memory,
                                    std::uint32_t memory_size_bytes,
                                    DispatchCallback callback,
                                    void* user = nullptr) noexcept;

[[nodiscard]] const char* compile_status_name(CompileStatus status) noexcept;
[[nodiscard]] const char* bytecode_status_name(BytecodeStatus status) noexcept;
[[nodiscard]] const char* execute_status_name(ExecuteStatus status) noexcept;

}  // namespace graph_plan_bytecode_vm

#endif
