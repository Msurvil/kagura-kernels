// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <span>

namespace ssm_scan {

enum class Backend { Auto, Scalar, AVX2 };

// AVX2 requires FMA and OS support for saving YMM registers.
[[nodiscard]] Backend default_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// All arrays are contiguous, row-major and caller-owned. A false return means
// an invalid extent or unavailable backend, with state and output unchanged.
// Writable buffers must be disjoint from one another and all inputs, except
// that convolution permits exactly in-place x and y.
struct Conv1d {
    std::size_t channels;
    std::size_t kernel_size;          // 3, 4 or 8
    std::span<const float> weights;   // [kernel_size, channels], oldest first
    std::span<const float> bias{};    // [channels] or empty
    bool silu = false;
};

// state is [kernel_size - 1, channels], oldest first, before and after a call.
// x and y are [channels] for decode or [tokens, channels] for 1..256 tokens.
[[nodiscard]] bool conv1d_decode_step(const Conv1d& conv, std::span<float> state,
    std::span<const float> x, std::span<float> y, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] bool conv1d_prefill_chunk(const Conv1d& conv, std::span<float> state,
    std::span<const float> x, std::span<float> y, Backend backend = Backend::Auto) noexcept;

struct Recurrence {
    std::span<const float> decay;     // [d_inner, d_state]
    std::span<const float> B, C;      // [d_state], 16, 64 or 128
    std::span<const float> D;         // [d_inner]
};

// h has the shape of decay. x and y have the shape of D.
[[nodiscard]] bool ssm_recurrence_step(const Recurrence& params, std::span<float> h,
    std::span<const float> x, std::span<float> y, Backend backend = Backend::Auto) noexcept;

struct GatedDelta {
    std::size_t heads, dk, dv;
    std::span<const float> q, k;          // [heads, dk]
    std::span<const float> v;             // [heads, dv]
    std::span<const float> alpha, beta;   // [heads]
    bool normalize_qk = false;            // Per head, zero vectors stay zero
};

// state is [heads, dk, dv], output is [heads, dv]. Each step rounds the
// updated matrix and its readout independently from binary64 to binary32.
[[nodiscard]] bool gated_delta_step(const GatedDelta& step, std::span<float> state,
    std::span<float> output, Backend backend = Backend::Auto) noexcept;

// Equal-sized spans, including overlapping ones. No hidden state or cursor.
[[nodiscard]] bool copy_state(std::span<const float> from, std::span<float> to) noexcept;
[[nodiscard]] inline bool snapshot_state(std::span<const float> state,
                                        std::span<float> snapshot) noexcept {
    return copy_state(state, snapshot);
}
[[nodiscard]] inline bool restore_state(std::span<float> state,
                                       std::span<const float> snapshot) noexcept {
    return copy_state(snapshot, state);
}

} // namespace ssm_scan
