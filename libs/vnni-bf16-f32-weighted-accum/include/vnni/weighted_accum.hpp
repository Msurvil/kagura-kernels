#pragma once

#include <vnni/formats.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace vnni {

enum class Backend { automatic, scalar, avx2, avx_vnni };
enum class Status { ok, invalid_shape, size_mismatch, overlap, unsupported_backend };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool available(Backend backend) noexcept;

// Equal element counts, disjoint storage. Empty spans are valid.
// An error from any operation leaves all destination elements unchanged.
[[nodiscard]] Status bf16_to_f32(std::span<const std::uint16_t> src, std::span<float> dst,
                                 Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status fp16_to_f32(std::span<const std::uint16_t> src, std::span<float> dst,
                                 Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status f32_to_bf16(std::span<const float> src, std::span<std::uint16_t> dst,
                                 Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status f32_to_fp16(std::span<const float> src, std::span<std::uint16_t> dst,
                                 Backend backend = Backend::automatic) noexcept;

inline constexpr std::size_t hidden_size = 5120;

struct Shape {
    std::size_t rows;  // 1..8
    std::size_t top_k; // 6..8
};

// Contiguous row-major experts[rows, top_k, hidden_size], weights[rows, top_k],
// out[rows, hidden_size]. Output storage must be disjoint from both inputs.
// Each dot product starts at +0 and visits k in increasing order. The previous
// output is added once, after the last expert. All operations round to FP32.
[[nodiscard]] Status accumulate_bf16(Shape shape, std::span<const std::uint16_t> experts,
                                     std::span<const float> weights, std::span<float> out,
                                     Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status accumulate_fp16(Shape shape, std::span<const std::uint16_t> experts,
                                     std::span<const float> weights, std::span<float> out,
                                     Backend backend = Backend::automatic) noexcept;
[[nodiscard]] Status accumulate_f32(Shape shape, std::span<const float> experts,
                                    std::span<const float> weights, std::span<float> out,
                                    Backend backend = Backend::automatic) noexcept;

} // namespace vnni
