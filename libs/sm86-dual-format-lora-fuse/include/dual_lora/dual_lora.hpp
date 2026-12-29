// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace dual_lora {

inline constexpr unsigned hidden = 5120;
inline constexpr unsigned intermediate = 2304;
inline constexpr unsigned routes_per_token = 6;
inline constexpr unsigned max_tokens = 8;
inline constexpr unsigned max_rank = 64;

enum class DType : unsigned { fp16, bf16, fp32 };

// All lengths and offsets count elements, never bytes. Views do not own storage.
// The same trivial descriptors can point to host storage or to device storage.
template<class T>
struct Buffer {
    T* data{};
    std::size_t size{};
};

struct AdapterView {
    const void* data{};  // uint16_t for fp16/bf16, float for fp32
    std::size_t size{};
    DType type{};
};

struct Slot {
    std::uint64_t a_offset{};  // transposed A stored as [rank, hidden]
    std::uint64_t b_offset{};  // B stored as [rank, intermediate]
    float alpha_over_r{};
};

constexpr std::size_t mask_words(std::size_t count) noexcept {
    return count / 32 + (count % 32 != 0);
}

struct DualLoraSlotTable {
    Buffer<const Slot> slots;
    Buffer<const std::uint32_t> active_words;  // bit (id % 32) in word (id / 32)
    std::size_t n_core{};  // [0,n_core) IQ2_XXS, remainder IQ1_S
};

struct Problem {
    unsigned tokens{};
    unsigned rank{};
    DualLoraSlotTable table;
    AdapterView a;
    AdapterView b;
    Buffer<const std::uint32_t> route_slots;  // [tokens, routes_per_token]
    Buffer<const float> x;                   // [tokens, hidden]
    Buffer<float> out_f32;                   // [tokens, routes_per_token, intermediate]
};

enum class Status {
    ok, bad_shape, bad_table, bad_buffer, bad_adapter, bad_route, bad_offset, bad_scale
};

// Layout validation never dereferences a buffer. Full validation and both
// accumulators use host buffers and reject invalid input before any write.
[[nodiscard]] Status validate_layout(const Problem&) noexcept;
[[nodiscard]] Status validate(const Problem&) noexcept;
[[nodiscard]] Status accumulate(const Problem&) noexcept;  // FP32
[[nodiscard]] Status oracle(const Problem&) noexcept;      // FP64, rounded once to FP32

// Round to nearest, ties to even when encoding.
[[nodiscard]] std::uint16_t to_fp16(float value) noexcept;
[[nodiscard]] std::uint16_t to_bf16(float value) noexcept;
[[nodiscard]] float from_fp16(std::uint16_t bits) noexcept;
[[nodiscard]] float from_bf16(std::uint16_t bits) noexcept;

}  // namespace dual_lora
