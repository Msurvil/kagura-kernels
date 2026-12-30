#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace graph_matmul_epilogue {

using NodeId = std::uint32_t;
inline constexpr NodeId invalid_node = (std::numeric_limits<NodeId>::max)();

enum class OpCode : std::uint8_t {
    Input,
    MatMul,
    BiasAdd,
    Activation,
    ResidualAdd,
    Cast,
    FusedMatMul,
    Dead
};

enum class ActivationKind : std::uint8_t {
    None,
    Relu,
    Gelu,
    Silu,
    Tanh
};

enum class DataType : std::uint8_t {
    Unknown,
    F32,
    F16,
    BF16,
    I8
};

struct Node {
    NodeId id = invalid_node;
    OpCode opcode = OpCode::Dead;
    std::array<NodeId, 4> inputs{invalid_node, invalid_node, invalid_node, invalid_node};
    std::uint8_t input_count = 0;
    ActivationKind activation = ActivationKind::None;
    DataType cast_type = DataType::Unknown;
    NodeId bias_source = invalid_node;
    NodeId residual_source = invalid_node;
    NodeId fused_matmul_source = invalid_node;
};

struct Match {
    bool valid = false;
    NodeId output = invalid_node;
    NodeId matmul = invalid_node;
    NodeId bias_add = invalid_node;
    NodeId bias_value = invalid_node;
    NodeId activation = invalid_node;
    ActivationKind activation_kind = ActivationKind::None;
    NodeId residual_add = invalid_node;
    NodeId residual_value = invalid_node;
    NodeId cast = invalid_node;
    DataType cast_type = DataType::Unknown;
    std::uint8_t stage_count = 0;

    [[nodiscard]] constexpr bool has_bias() const noexcept {
        return bias_add != invalid_node;
    }

    [[nodiscard]] constexpr bool has_activation() const noexcept {
        return activation != invalid_node;
    }

    [[nodiscard]] constexpr bool has_residual() const noexcept {
        return residual_add != invalid_node;
    }

    [[nodiscard]] constexpr bool has_cast() const noexcept {
        return cast != invalid_node;
    }

    [[nodiscard]] constexpr bool has_epilogue() const noexcept {
        return stage_count != 0;
    }
};

}  // namespace graph_matmul_epilogue
