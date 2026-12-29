// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mxfp4 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t max_tokens = 8;

struct BlockQ8_32 {
    float scale;
    std::int32_t sum;  // Sum of the signed codes, before scaling.
    std::array<std::int8_t, block_size> qs;
};

// E2M1 codes: byte i holds lane i in its low nibble and lane i+16 in its high nibble.
struct BlockMXFP4 {
    std::uint8_t e8m0;
    std::array<std::uint8_t, block_size / 2> qs;
};

static_assert(sizeof(BlockQ8_32) == 40 && sizeof(BlockMXFP4) == 17);

enum class Backend { automatic, scalar, avx2, avx_vnni };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool available(Backend backend) noexcept;

// Returns zero for an invalid shape or an unrepresentable workspace byte count.
[[nodiscard]] std::size_t required_blocks(std::size_t tokens, std::size_t width) noexcept;

class Q8Cache;

// Stride is in floats, zero means contiguous. Invalid arguments or an unsupported
// backend return an empty view without touching storage. Buffers must be disjoint.
[[nodiscard]] Q8Cache quantize_once(std::span<const float> input, std::size_t tokens,
                                    std::size_t width, std::span<BlockQ8_32> storage,
                                    Backend backend = Backend::automatic,
                                    std::size_t stride = 0) noexcept;

// Non-owning, read-only view. Keep the used prefix of storage alive and unchanged
// through the last consumer. The original float input can be released immediately.
class Q8Cache {
public:
    Q8Cache() noexcept = default;

    [[nodiscard]] explicit operator bool() const noexcept { return !blocks_.empty(); }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] std::size_t tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::size_t width() const noexcept { return width_; }
    [[nodiscard]] std::size_t blocks_per_token() const noexcept { return pitch_; }
    [[nodiscard]] std::span<const BlockQ8_32> blocks() const noexcept { return blocks_; }

    [[nodiscard]] std::span<const BlockQ8_32> token(std::size_t index) const noexcept {
        if (index >= tokens_) return {};
        return blocks_.subspan(index * pitch_, pitch_);
    }

    // Route one token or a contiguous group to an expert without copying blocks.
    [[nodiscard]] Q8Cache subbatch(std::size_t first, std::size_t count = 1) const noexcept {
        if (first >= tokens_ || count == 0 || count > tokens_ - first) return {};
        auto view = *this;
        view.blocks_ = blocks_.subspan(first * pitch_, count * pitch_);
        view.tokens_ = count;
        return view;
    }

    // Contiguous weights [rows][blocks_per_token], output [tokens][rows].
    // Output must be disjoint from all inputs. On failure nothing is written.
    [[nodiscard]] bool apply_expert(std::span<const BlockMXFP4> weights, std::size_t rows,
                                    std::span<float> output) const noexcept;

private:
    friend Q8Cache quantize_once(std::span<const float>, std::size_t, std::size_t,
                                 std::span<BlockQ8_32>, Backend, std::size_t) noexcept;
    std::span<const BlockQ8_32> blocks_{};
    std::size_t tokens_{};
    std::size_t width_{};
    std::size_t pitch_{};
    Backend backend_{Backend::automatic};
};

}  // namespace mxfp4
