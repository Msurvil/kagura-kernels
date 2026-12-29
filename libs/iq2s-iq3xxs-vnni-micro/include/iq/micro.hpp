#pragma once

#include "iq/blocks.hpp"

#include <span>
#include <variant>

namespace iq {

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };
enum class RowMode { One, Two };
enum class Status { Ok, InvalidShape, UnsupportedBackend, NonFinite };

[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Each row contains cols / QK_K consecutive blocks. All views borrow storage.
struct MatrixView {
    std::variant<std::span<const BlockIQ2XS>, std::span<const BlockIQ2S>,
                 std::span<const BlockIQ3XXS>> blocks;
    std::size_t rows;
    std::size_t cols;
};

struct HeterogeneousExpertView {
    MatrixView gate; // I x H
    MatrixView up;   // I x H
    MatrixView down; // H x I
};

struct ExpertWorkspace {
    std::span<float> gate;       // M x I
    std::span<float> up;         // M x I
    std::span<BlockQ8K> hidden;  // M x (I / 256)
};

// Token-major input and output. Provide disjoint input, output and scratch.
// Explicit ISA requests return UnsupportedBackend on incompatible CPUs.
[[nodiscard]] Status gemv(const MatrixView& weights, std::span<const BlockQ8K> input,
                          std::span<float> output, unsigned tokens,
                          Backend backend = Backend::Auto, RowMode mode = RowMode::Two) noexcept;

// Quantize complete 256-element blocks of finite values, including block sums.
[[nodiscard]] Status quantize_q8_k(std::span<const float> input,
                                   std::span<BlockQ8K> output) noexcept;

// down(Q8_K(silu(gate(input)) * up(input)))
[[nodiscard]] Status expert(const HeterogeneousExpertView& weights,
                            std::span<const BlockQ8K> input, std::span<float> output,
                            ExpertWorkspace scratch, unsigned tokens,
                            Backend backend = Backend::Auto, RowMode mode = RowMode::Two) noexcept;

} // namespace iq
