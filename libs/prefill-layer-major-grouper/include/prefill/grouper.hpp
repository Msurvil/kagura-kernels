#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace prefill {

inline constexpr std::uint32_t max_tokens = 4096;
inline constexpr std::uint32_t max_experts = 256;

enum class Status {
    ok,
    invalid_shape,
    insufficient_storage,
    invalid_expert,
    invalid_buckets,
    invalid_workers,
    invalid_width
};

struct Shape {
    std::uint32_t tokens;
    std::uint32_t experts;
    std::uint32_t top_k;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return tokens <= max_tokens && experts >= 8 && experts <= max_experts &&
               top_k >= 1 && top_k <= experts;
    }

    [[nodiscard]] constexpr std::size_t routes() const noexcept {
        return static_cast<std::size_t>(tokens) * top_k;
    }
};

// The caller owns all arrays. Keep writable ranges distinct from one another
// and from input data, including the backing arrays of any live bucket view.
struct BucketStorage {
    std::span<std::uint32_t> expert_offsets;
    std::span<std::uint16_t> active_experts;
    std::span<std::uint16_t> token_indices;
    std::span<float> gate_weights;
    std::span<std::uint8_t> slot_ranks;
};

// Read-only prefixes of the storage used by a successful group() call.
struct Buckets {
    Shape shape;
    std::span<const std::uint32_t> expert_offsets;
    std::span<const std::uint16_t> active_experts;
    std::span<const std::uint16_t> token_indices;
    std::span<const float> gate_weights;
    std::span<const std::uint8_t> slot_ranks;

    [[nodiscard]] constexpr std::uint32_t bucket_len(std::size_t expert) const noexcept {
        return expert_offsets[expert + 1] - expert_offsets[expert];
    }
};

struct GroupResult {
    Status status;
    Buckets buckets;
};

// Routes are in [token][slot] order. Duplicate experts retain distinct slots.
// Failure leaves every output unchanged and returns an empty view.
[[nodiscard]] GroupResult group(Shape shape, std::span<const std::uint16_t> expert_ids,
                                std::span<const float> weights, BucketStorage storage) noexcept;

} // namespace prefill
