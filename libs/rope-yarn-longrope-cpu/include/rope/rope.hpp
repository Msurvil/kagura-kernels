// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

namespace rope {

enum class Variant { Standard, LinearScale, NtkAware, YaRN, LongRoPE };
enum class Layout { NeoX, GPTJ };
enum class Backend { Auto, Scalar, AVX2 };
enum class Amplitude { Unit, ApplyMscale };

struct Config {
    std::size_t rotary_dim{};
    Variant variant = Variant::Standard;
    double base = 10000.0;
    double scale = 1.0;
    std::size_t original_context = 4096;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    std::span<const float> short_factor{};
    std::span<const float> long_factor{};
};

struct Frequencies {
    std::vector<double> inv_freq;
    double mscale = 1.0;
};

// LongRoPE selects long_factor when context_length exceeds original_context.
[[nodiscard]] Frequencies build_frequencies(const Config& config, std::size_t context_length);

using Position = std::int32_t;

class Table {
public:
    // The Config overload uses positions as the effective context length.
    Table(const Config& config, std::size_t positions, Amplitude amplitude = Amplitude::Unit);
    Table(const Frequencies& frequencies, std::size_t positions,
          Amplitude amplitude = Amplitude::Unit);

    [[nodiscard]] std::size_t rotary_dim() const noexcept { return pairs_ * 2; }
    [[nodiscard]] std::size_t positions() const noexcept { return values_.size() / rotary_dim(); }
    [[nodiscard]] double mscale() const noexcept { return mscale_; }

    struct Row {
        std::span<const float> cos;
        std::span<const float> sin;
    };
    [[nodiscard]] Row row(std::size_t position) const;

private:
    std::vector<float> values_;
    std::size_t pairs_;
    double mscale_;
};

// IEEE binary16 and bfloat16 storage, with round-to-nearest-even from float.
struct fp16 {
    std::uint16_t bits{};
    fp16() = default;
    explicit fp16(float value) noexcept;
    explicit operator float() const noexcept;
};

struct bf16 {
    std::uint16_t bits{};
    bf16() = default;
    explicit bf16(float value) noexcept;
    explicit operator float() const noexcept;
};

// Contiguous, mutable [tokens, n_heads, head_dim]. Token count comes from IDs.
struct TensorView {
    std::variant<std::span<float>, std::span<fp16>, std::span<bf16>> data;
    std::size_t n_heads{};
    std::size_t head_dim{};
    Layout layout = Layout::NeoX;
};

struct Positions3D {
    std::span<const Position> temporal, height, width;
};

// All section lengths count rotary pairs, including in the NeoX layout.
struct Sections {
    std::size_t temporal, height, width;
};

// Returns the backend Auto will use. FP16 SIMD also requires F16C.
[[nodiscard]] Backend best_backend(const TensorView& tensor) noexcept;

// Valid calls allocate no memory. The table fixes the length of the rotary prefix.
// Invalid shapes, IDs and unsupported forced backends fail before any writes.
void apply_rope_1d(TensorView tensor, const Table& table, std::span<const Position> positions,
                   Backend backend = Backend::Auto);
void apply_mrope_3d(TensorView tensor, const Table& table, Positions3D positions,
                    Sections sections, Backend backend = Backend::Auto);

} // namespace rope
