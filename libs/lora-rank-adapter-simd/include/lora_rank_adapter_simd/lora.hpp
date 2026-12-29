// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace lora {

enum class WeightType { FP32, FP16, BF16 };
enum class Backend { Auto, Scalar, AVX2 };
enum class Status {
    Ok,
    InvalidAdapter,
    InvalidAdapterId,
    DimensionMismatch,
    BufferTooSmall,
    UnsupportedBackend
};

// Contiguous native-endian elements. 16-bit spans contain the raw bit patterns.
class Weights {
public:
    constexpr Weights() noexcept = default;
    static constexpr Weights fp32(std::span<const float> values) noexcept {
        return {WeightType::FP32, values.data(), values.size()};
    }
    static constexpr Weights fp16(std::span<const std::uint16_t> values) noexcept {
        return {WeightType::FP16, values.data(), values.size()};
    }
    static constexpr Weights bf16(std::span<const std::uint16_t> values) noexcept {
        return {WeightType::BF16, values.data(), values.size()};
    }

    constexpr WeightType type() const noexcept { return type_; }
    constexpr const void* data() const noexcept { return data_; }
    constexpr std::size_t size() const noexcept { return size_; }

private:
    constexpr Weights(WeightType type, const void* data, std::size_t size) noexcept
        : type_(type), data_(data), size_(size) {}

    WeightType type_ = WeightType::FP32;
    const void* data_ = nullptr;
    std::size_t size_ = 0;
};

struct LoraAdapterView {
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    std::size_t rank = 0;
    float alpha = 0;
    Weights a;  // [rank, in_dim], row major
    Weights b;  // [out_dim, rank], same format as A

    [[nodiscard]] bool valid() const noexcept;
    // Precondition: valid().
    [[nodiscard]] float scale() const noexcept { return alpha / static_cast<float>(rank); }
};

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// x and y are contiguous row-major FP32 [tokens, in_dim] and [tokens, out_dim].
// Writable buffers must be disjoint from one another and from all inputs.
// All validation precedes updates to y. Scratch holds tokens * rank floats.
[[nodiscard]] Status lora_apply_single(
    const LoraAdapterView& adapter, std::size_t tokens,
    std::span<const float> x, std::span<float> y, std::span<float> scratch,
    Backend backend = Backend::Auto) noexcept;

// One ID per token. -1 leaves the row untouched. Active adapters must share
// in_dim and out_dim. Provide ids.size() * max_active_rank floats and
// ids.size() + adapters.size() indices. No workspace is needed for all -1.
[[nodiscard]] Status lora_apply_batched_heterogeneous(
    std::span<const LoraAdapterView> adapters, std::span<const std::int32_t> ids,
    std::span<const float> x, std::span<float> y, std::span<float> scratch,
    std::span<std::size_t> grouping, Backend backend = Backend::Auto) noexcept;

}  // namespace lora
