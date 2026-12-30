#include "graph_plan_bytecode_vm/bytecode_vm.hpp"

#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace graph_plan_bytecode_vm {
namespace {

constexpr std::uint32_t kMagic = 0x314D5647u;
constexpr std::uint16_t kVersion = 1;
constexpr std::uint16_t kHeaderSize = 48;
constexpr std::uint32_t kInstructionSize = 24;
constexpr std::uint32_t kBindingSize = 12;
constexpr std::uint8_t kDispatchOpcode = 1;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

enum HeaderOffset : std::uint32_t {
    magic_offset = 0,
    version_offset = 4,
    header_size_offset = 6,
    instruction_count_offset = 8,
    dispatch_count_offset = 12,
    binding_count_offset = 16,
    instruction_offset_offset = 20,
    binding_offset_offset = 24,
    byte_size_offset = 28,
    memory_size_offset = 32,
    fingerprint_low_offset = 36,
    fingerprint_high_offset = 40,
    reserved_offset = 44
};

struct HeaderFields {
    std::uint32_t instruction_count = 0;
    std::uint32_t dispatch_count = 0;
    std::uint32_t binding_count = 0;
    std::uint32_t instruction_offset = 0;
    std::uint32_t binding_offset = 0;
    std::uint32_t byte_size = 0;
    std::uint32_t memory_size = 0;
    std::uint64_t fingerprint = 0;
};

[[nodiscard]] std::uint8_t byte_value(const std::byte* value) noexcept {
    return std::to_integer<std::uint8_t>(*value);
}

[[nodiscard]] std::uint16_t read_u16(const std::byte* data) noexcept {
    return static_cast<std::uint16_t>(byte_value(data)) |
           static_cast<std::uint16_t>(byte_value(data + 1) << 8u);
}

[[nodiscard]] std::uint32_t read_u32(const std::byte* data) noexcept {
    return static_cast<std::uint32_t>(byte_value(data)) |
           (static_cast<std::uint32_t>(byte_value(data + 1)) << 8u) |
           (static_cast<std::uint32_t>(byte_value(data + 2)) << 16u) |
           (static_cast<std::uint32_t>(byte_value(data + 3)) << 24u);
}

[[nodiscard]] std::uint64_t read_u64(const std::byte* data) noexcept {
    return static_cast<std::uint64_t>(read_u32(data)) |
           (static_cast<std::uint64_t>(read_u32(data + 4)) << 32u);
}

void write_u16(std::byte* data, std::uint16_t value) noexcept {
    data[0] = static_cast<std::byte>(value & 0xffu);
    data[1] = static_cast<std::byte>((value >> 8u) & 0xffu);
}

void write_u32(std::byte* data, std::uint32_t value) noexcept {
    data[0] = static_cast<std::byte>(value & 0xffu);
    data[1] = static_cast<std::byte>((value >> 8u) & 0xffu);
    data[2] = static_cast<std::byte>((value >> 16u) & 0xffu);
    data[3] = static_cast<std::byte>((value >> 24u) & 0xffu);
}

void write_u64(std::byte* data, std::uint64_t value) noexcept {
    write_u32(data, static_cast<std::uint32_t>(value));
    write_u32(data + 4, static_cast<std::uint32_t>(value >> 32u));
}

void hash_byte(std::uint64_t& hash, std::uint8_t value) noexcept {
    hash ^= value;
    hash *= kFnvPrime;
}

void hash_u32(std::uint64_t& hash, std::uint32_t value) noexcept {
    hash_byte(hash, static_cast<std::uint8_t>(value));
    hash_byte(hash, static_cast<std::uint8_t>(value >> 8u));
    hash_byte(hash, static_cast<std::uint8_t>(value >> 16u));
    hash_byte(hash, static_cast<std::uint8_t>(value >> 24u));
}

[[nodiscard]] const TensorSlot* find_slot(std::span<const TensorSlot> slots,
                                          std::uint32_t tensor_id) noexcept {
    for (const TensorSlot& slot : slots) {
        if (slot.tensor_id == tensor_id) {
            return &slot;
        }
    }
    return nullptr;
}

void hash_plan(std::uint64_t& hash, const PlanView& plan) noexcept {
    hash_u32(hash, plan.memory_size_bytes);
    hash_u32(hash, static_cast<std::uint32_t>(plan.tensors.size()));
    for (const TensorSlot& slot : plan.tensors) {
        hash_u32(hash, slot.tensor_id);
        hash_u32(hash, slot.byte_offset);
        hash_u32(hash, slot.byte_size);
    }
    hash_u32(hash, static_cast<std::uint32_t>(plan.dispatches.size()));
    for (const DispatchDesc& dispatch : plan.dispatches) {
        hash_u32(hash, dispatch.operator_id);
        hash_u32(hash, dispatch.kernel_id);
        hash_byte(hash, dispatch.flags);
        hash_u32(hash, static_cast<std::uint32_t>(dispatch.inputs.size()));
        for (std::uint32_t tensor_id : dispatch.inputs) {
            hash_u32(hash, tensor_id);
        }
        hash_u32(hash, static_cast<std::uint32_t>(dispatch.outputs.size()));
        for (std::uint32_t tensor_id : dispatch.outputs) {
            hash_u32(hash, tensor_id);
        }
    }
}

[[nodiscard]] BytecodeStatus decode_header(std::span<const std::byte> bytecode,
                                           HeaderFields& header) noexcept {
    if (bytecode.size() < kHeaderSize) {
        return BytecodeStatus::truncated;
    }
    const std::byte* data = bytecode.data();
    if (read_u32(data + magic_offset) != kMagic) {
        return BytecodeStatus::bad_magic;
    }
    if (read_u16(data + version_offset) != kVersion) {
        return BytecodeStatus::unsupported_version;
    }
    if (read_u16(data + header_size_offset) != kHeaderSize) {
        return BytecodeStatus::bad_layout;
    }

    header.instruction_count = read_u32(data + instruction_count_offset);
    header.dispatch_count = read_u32(data + dispatch_count_offset);
    header.binding_count = read_u32(data + binding_count_offset);
    header.instruction_offset = read_u32(data + instruction_offset_offset);
    header.binding_offset = read_u32(data + binding_offset_offset);
    header.byte_size = read_u32(data + byte_size_offset);
    header.memory_size = read_u32(data + memory_size_offset);
    header.fingerprint = read_u64(data + fingerprint_low_offset);

    if (header.byte_size != bytecode.size() || header.byte_size < kHeaderSize ||
        header.instruction_offset != kHeaderSize ||
        header.dispatch_count > header.instruction_count) {
        return BytecodeStatus::bad_layout;
    }

    const std::uint64_t instruction_end =
        static_cast<std::uint64_t>(header.instruction_offset) +
        static_cast<std::uint64_t>(header.instruction_count) * kInstructionSize;
    const std::uint64_t binding_end =
        static_cast<std::uint64_t>(header.binding_offset) +
        static_cast<std::uint64_t>(header.binding_count) * kBindingSize;
    if (instruction_end > std::numeric_limits<std::uint32_t>::max() ||
        binding_end > std::numeric_limits<std::uint32_t>::max() ||
        header.binding_offset != instruction_end || binding_end != header.byte_size) {
        return BytecodeStatus::bad_layout;
    }
    return BytecodeStatus::ok;
}

[[nodiscard]] bool binding_range_is_valid(const HeaderFields& header,
                                          std::uint32_t start,
                                          std::uint16_t count) noexcept {
    return static_cast<std::uint64_t>(start) + count <= header.binding_count;
}

}  // namespace

CompiledPlan::CompiledPlan(std::vector<std::byte>&& bytes) noexcept
    : bytes_(std::move(bytes)) {}

bool CompiledPlan::empty() const noexcept {
    return bytes_.empty();
}

std::span<const std::byte> CompiledPlan::bytes() const noexcept {
    return std::span<const std::byte>(bytes_.data(), bytes_.size());
}

CompileResult compile_plan(const PlanView& plan, const CompileOptions& options) {
    CompileResult result{};
    if (plan.tensors.size() > std::numeric_limits<std::uint32_t>::max() ||
        plan.dispatches.size() > std::numeric_limits<std::uint32_t>::max()) {
        result.status = CompileStatus::invalid_plan;
        return result;
    }
    if (plan.dispatches.size() > options.max_instructions) {
        result.status = CompileStatus::too_many_instructions;
        return result;
    }

    for (std::size_t index = 0; index < plan.tensors.size(); ++index) {
        const TensorSlot& slot = plan.tensors[index];
        if (static_cast<std::uint64_t>(slot.byte_offset) + slot.byte_size >
            plan.memory_size_bytes) {
            result.status = CompileStatus::memory_range_overflow;
            return result;
        }
        for (std::size_t prior = 0; prior < index; ++prior) {
            if (plan.tensors[prior].tensor_id == slot.tensor_id) {
                result.status = CompileStatus::duplicate_tensor_id;
                return result;
            }
        }
    }

    std::uint64_t binding_count = 0;
    for (const DispatchDesc& dispatch : plan.dispatches) {
        if (dispatch.inputs.size() > std::numeric_limits<std::uint16_t>::max() ||
            dispatch.outputs.size() > std::numeric_limits<std::uint16_t>::max()) {
            result.status = CompileStatus::invalid_dispatch;
            return result;
        }
        binding_count += dispatch.inputs.size();
        binding_count += dispatch.outputs.size();
        if (binding_count > options.max_bindings) {
            result.status = CompileStatus::too_many_bindings;
            return result;
        }
        for (std::uint32_t tensor_id : dispatch.inputs) {
            if (find_slot(plan.tensors, tensor_id) == nullptr) {
                result.status = CompileStatus::unknown_tensor_id;
                return result;
            }
        }
        for (std::uint32_t tensor_id : dispatch.outputs) {
            if (find_slot(plan.tensors, tensor_id) == nullptr) {
                result.status = CompileStatus::unknown_tensor_id;
                return result;
            }
        }
    }

    const std::uint64_t instruction_bytes =
        static_cast<std::uint64_t>(plan.dispatches.size()) * kInstructionSize;
    const std::uint64_t binding_bytes = binding_count * kBindingSize;
    const std::uint64_t total_bytes = kHeaderSize + instruction_bytes + binding_bytes;
    if (binding_count > std::numeric_limits<std::uint32_t>::max() ||
        total_bytes > std::numeric_limits<std::uint32_t>::max() ||
        total_bytes > std::numeric_limits<std::size_t>::max()) {
        result.status = CompileStatus::bytecode_too_large;
        return result;
    }

    std::uint64_t fingerprint = kFnvOffset;
    hash_plan(fingerprint, plan);

    try {
        std::vector<std::byte> bytes(static_cast<std::size_t>(total_bytes));
        std::byte* data = bytes.data();
        write_u32(data + magic_offset, kMagic);
        write_u16(data + version_offset, kVersion);
        write_u16(data + header_size_offset, kHeaderSize);
        write_u32(data + instruction_count_offset,
                  static_cast<std::uint32_t>(plan.dispatches.size()));
        write_u32(data + dispatch_count_offset,
                  static_cast<std::uint32_t>(plan.dispatches.size()));
        write_u32(data + binding_count_offset, static_cast<std::uint32_t>(binding_count));
        write_u32(data + instruction_offset_offset, kHeaderSize);
        const std::uint32_t binding_offset =
            static_cast<std::uint32_t>(kHeaderSize + instruction_bytes);
        write_u32(data + binding_offset_offset, binding_offset);
        write_u32(data + byte_size_offset, static_cast<std::uint32_t>(total_bytes));
        write_u32(data + memory_size_offset, plan.memory_size_bytes);
        write_u64(data + fingerprint_low_offset, fingerprint);
        write_u32(data + reserved_offset, 0);

        std::uint32_t binding_cursor = 0;
        for (std::size_t index = 0; index < plan.dispatches.size(); ++index) {
            const DispatchDesc& dispatch = plan.dispatches[index];
            std::byte* instruction = data + kHeaderSize + index * kInstructionSize;
            instruction[0] = static_cast<std::byte>(kDispatchOpcode);
            instruction[1] = static_cast<std::byte>(dispatch.flags);
            write_u16(instruction + 2, static_cast<std::uint16_t>(dispatch.inputs.size()));
            write_u16(instruction + 4, static_cast<std::uint16_t>(dispatch.outputs.size()));
            write_u16(instruction + 6, 0);
            write_u32(instruction + 8, dispatch.operator_id);
            write_u32(instruction + 12, dispatch.kernel_id);
            const std::uint32_t input_start = binding_cursor;
            write_u32(instruction + 16, input_start);
            for (std::uint32_t tensor_id : dispatch.inputs) {
                const TensorSlot* slot = find_slot(plan.tensors, tensor_id);
                std::byte* binding = data + binding_offset +
                                     static_cast<std::size_t>(binding_cursor) * kBindingSize;
                write_u32(binding, slot->tensor_id);
                write_u32(binding + 4, slot->byte_offset);
                write_u32(binding + 8, slot->byte_size);
                ++binding_cursor;
            }
            const std::uint32_t output_start = binding_cursor;
            write_u32(instruction + 20, output_start);
            for (std::uint32_t tensor_id : dispatch.outputs) {
                const TensorSlot* slot = find_slot(plan.tensors, tensor_id);
                std::byte* binding = data + binding_offset +
                                     static_cast<std::size_t>(binding_cursor) * kBindingSize;
                write_u32(binding, slot->tensor_id);
                write_u32(binding + 4, slot->byte_offset);
                write_u32(binding + 8, slot->byte_size);
                ++binding_cursor;
            }
        }
        result.status = CompileStatus::ok;
        result.plan = CompiledPlan(std::move(bytes));
        return result;
    } catch (const std::bad_alloc&) {
        result.status = CompileStatus::allocation_failure;
        return result;
    } catch (const std::length_error&) {
        result.status = CompileStatus::bytecode_too_large;
        return result;
    }
}

std::uint32_t BindingRange::size() const noexcept {
    return count_;
}

TensorBinding BindingRange::operator[](std::uint32_t index) const noexcept {
    if (index >= count_ || data_ == nullptr) {
        return {};
    }
    const std::byte* data = data_ + static_cast<std::size_t>(index) * kBindingSize;
    return TensorBinding{read_u32(data), read_u32(data + 4), read_u32(data + 8)};
}

BindingRange::BindingRange(const std::byte* data, std::uint32_t count) noexcept
    : data_(data), count_(count) {}

BytecodeStatus inspect_bytecode(std::span<const std::byte> bytecode,
                                BytecodeInfo& info) noexcept {
    HeaderFields header{};
    const BytecodeStatus header_status = decode_header(bytecode, header);
    if (header_status != BytecodeStatus::ok) {
        return header_status;
    }

    std::uint32_t dispatches = 0;
    const std::byte* data = bytecode.data();
    for (std::uint32_t index = 0; index < header.instruction_count; ++index) {
        const std::byte* instruction =
            data + header.instruction_offset + static_cast<std::size_t>(index) * kInstructionSize;
        if (byte_value(instruction) != kDispatchOpcode) {
            return BytecodeStatus::unknown_opcode;
        }
        const std::uint16_t input_count = read_u16(instruction + 2);
        const std::uint16_t output_count = read_u16(instruction + 4);
        if (!binding_range_is_valid(header, read_u32(instruction + 16), input_count) ||
            !binding_range_is_valid(header, read_u32(instruction + 20), output_count)) {
            return BytecodeStatus::bad_layout;
        }
        ++dispatches;
    }
    if (dispatches != header.dispatch_count) {
        return BytecodeStatus::bad_layout;
    }

    const std::byte* bindings = data + header.binding_offset;
    for (std::uint32_t index = 0; index < header.binding_count; ++index) {
        const std::byte* binding = bindings + static_cast<std::size_t>(index) * kBindingSize;
        const std::uint64_t end = static_cast<std::uint64_t>(read_u32(binding + 4)) +
                                  read_u32(binding + 8);
        if (end > header.memory_size) {
            return BytecodeStatus::bad_layout;
        }
    }

    info.instruction_count = header.instruction_count;
    info.dispatch_count = header.dispatch_count;
    info.binding_count = header.binding_count;
    info.memory_size_bytes = header.memory_size;
    info.byte_size = header.byte_size;
    info.fingerprint = header.fingerprint;
    return BytecodeStatus::ok;
}

ExecuteResult execute(std::span<const std::byte> bytecode,
                      std::byte* memory,
                      std::uint32_t memory_size_bytes,
                      DispatchCallback callback,
                      void* user) noexcept {
    ExecuteResult result{};
    HeaderFields header{};
    if (decode_header(bytecode, header) != BytecodeStatus::ok ||
        header.memory_size > memory_size_bytes ||
        (header.memory_size != 0 && memory == nullptr)) {
        result.status = ExecuteStatus::invalid_bytecode;
        return result;
    }

    const std::byte* data = bytecode.data();
    const std::byte* bindings = data + header.binding_offset;
    for (std::uint32_t binding_index = 0; binding_index < header.binding_count; ++binding_index) {
        const std::byte* binding =
            bindings + static_cast<std::size_t>(binding_index) * kBindingSize;
        const std::uint64_t end = static_cast<std::uint64_t>(read_u32(binding + 4)) +
                                  read_u32(binding + 8);
        if (end > header.memory_size) {
            result.status = ExecuteStatus::invalid_bytecode;
            return result;
        }
    }

    if (callback == nullptr && header.dispatch_count != 0) {
        BytecodeInfo ignored{};
        if (inspect_bytecode(bytecode, ignored) != BytecodeStatus::ok) {
            result.status = ExecuteStatus::invalid_bytecode;
        } else {
            result.status = ExecuteStatus::callback_missing;
        }
        return result;
    }

    for (std::uint32_t index = 0; index < header.instruction_count; ++index) {
        const std::byte* instruction =
            data + header.instruction_offset + static_cast<std::size_t>(index) * kInstructionSize;
        if (byte_value(instruction) != kDispatchOpcode) {
            result.status = ExecuteStatus::invalid_bytecode;
            return result;
        }
        const std::uint16_t input_count = read_u16(instruction + 2);
        const std::uint16_t output_count = read_u16(instruction + 4);
        const std::uint32_t input_start = read_u32(instruction + 16);
        const std::uint32_t output_start = read_u32(instruction + 20);
        if (!binding_range_is_valid(header, input_start, input_count) ||
            !binding_range_is_valid(header, output_start, output_count)) {
            result.status = ExecuteStatus::invalid_bytecode;
            return result;
        }

        DispatchInvocation invocation{};
        invocation.memory = memory;
        invocation.memory_size = header.memory_size;
        invocation.operator_id = read_u32(instruction + 8);
        invocation.kernel_id = read_u32(instruction + 12);
        invocation.flags = byte_value(instruction + 1);
        invocation.inputs = BindingRange(
            bindings + static_cast<std::size_t>(input_start) * kBindingSize, input_count);
        invocation.outputs = BindingRange(
            bindings + static_cast<std::size_t>(output_start) * kBindingSize, output_count);
        ++result.instructions_executed;
        ++result.dispatches_executed;
        if (callback != nullptr && !callback(invocation, user)) {
            result.status = ExecuteStatus::callback_failed;
            return result;
        }
    }
    result.status = ExecuteStatus::completed;
    return result;
}

const char* compile_status_name(CompileStatus status) noexcept {
    switch (status) {
        case CompileStatus::ok: return "ok";
        case CompileStatus::invalid_plan: return "invalid_plan";
        case CompileStatus::duplicate_tensor_id: return "duplicate_tensor_id";
        case CompileStatus::unknown_tensor_id: return "unknown_tensor_id";
        case CompileStatus::memory_range_overflow: return "memory_range_overflow";
        case CompileStatus::invalid_dispatch: return "invalid_dispatch";
        case CompileStatus::too_many_instructions: return "too_many_instructions";
        case CompileStatus::too_many_bindings: return "too_many_bindings";
        case CompileStatus::bytecode_too_large: return "bytecode_too_large";
        case CompileStatus::allocation_failure: return "allocation_failure";
    }
    return "unknown";
}

const char* bytecode_status_name(BytecodeStatus status) noexcept {
    switch (status) {
        case BytecodeStatus::ok: return "ok";
        case BytecodeStatus::truncated: return "truncated";
        case BytecodeStatus::bad_magic: return "bad_magic";
        case BytecodeStatus::unsupported_version: return "unsupported_version";
        case BytecodeStatus::bad_layout: return "bad_layout";
        case BytecodeStatus::unknown_opcode: return "unknown_opcode";
    }
    return "unknown";
}

const char* execute_status_name(ExecuteStatus status) noexcept {
    switch (status) {
        case ExecuteStatus::completed: return "completed";
        case ExecuteStatus::invalid_bytecode: return "invalid_bytecode";
        case ExecuteStatus::callback_missing: return "callback_missing";
        case ExecuteStatus::callback_failed: return "callback_failed";
    }
    return "unknown";
}

}  // namespace graph_plan_bytecode_vm
