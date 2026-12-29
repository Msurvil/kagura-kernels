// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace spec_verify {

enum class Mode { greedy, sample };
enum class Format { logits, probabilities };

struct Result {
    std::int32_t accepted_count;
    std::int32_t bonus_token;
    std::uint64_t rollback_mask;
    bool operator==(const Result&) const = default;
};

inline constexpr Result invalid_result{-1, -1, 0};

// Contiguous, batch-major arrays. Each distribution occupies vocab_size floats.
// Use host pointers for verify(), device pointers for launch().
struct Batch {
    const float* target = nullptr;          // [batch_size, steps + 1, vocab_size]
    const float* draft = nullptr;           // [batch_size, steps, vocab_size], optional in greedy
    const std::int32_t* proposals = nullptr; // [batch_size, steps]
    Result* results = nullptr;             // [batch_size]
    const std::uint8_t* slots = nullptr;   // optional [batch_size, steps], distinct IDs in [0,63]
    std::int32_t batch_size = 0;
    std::int32_t steps = 0;                // 1..8
    std::int32_t vocab_size = 0;
    Mode mode = Mode::sample;
    Format format = Format::logits;
    std::uint64_t seed = 0;
    std::uint64_t sequence_base = 0;       // Philox stream of the first batch item
    const std::uint64_t* sequence_ids = nullptr; // [batch_size], overrides sequence_base
};

// Check metadata without dereferencing arrays. Invalid metadata leaves outputs untouched.
[[nodiscard]] bool valid(const Batch& batch) noexcept;

// Allocation-free scalar oracle. Invalid row contents yield invalid_result for that item.
[[nodiscard]] bool verify(const Batch& batch) noexcept;

} // namespace spec_verify
