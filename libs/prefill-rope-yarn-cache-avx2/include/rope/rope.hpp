#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace rope {

enum class Scaling { base, linear, ntk_aware, ntk_by_parts, yarn };
enum class Layout { interleaved, half_split };
enum class Backend { automatic, scalar, avx2 };

struct Config {
    std::size_t head_dim = 128;
    double base_theta = 10000.0;
    std::size_t orig_ctx = 4096;
    std::size_t target_ctx = 4096;
    Scaling scaling = Scaling::base;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    bool apply_mscale = false;
};

// One position per token, shared across all heads. Leave position_ids empty
// for first_position, first_position + 1, ... . Use zero offset with IDs.
struct Batch {
    std::size_t tokens;
    std::size_t num_heads;
    Layout layout = Layout::interleaved;
    std::size_t first_position = 0;
    std::span<const std::size_t> position_ids{};
};

struct BFloat16 {
    std::uint16_t bits{};

    constexpr BFloat16() noexcept = default;
    explicit constexpr BFloat16(float value) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(value);
        // Preserve the sign and high payload of NaNs and quiet them.
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            bits = static_cast<std::uint16_t>((u >> 16) | 0x40u);
        } else {
            // Round to nearest, ties to even.
            bits = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }
    explicit constexpr operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};
static_assert(sizeof(BFloat16) == 2);

struct Row {
    std::span<const float> cos;
    std::span<const float> sin;
};

// Immutable after construction. All row views borrow the cache's lifetime.
class Cache {
public:
    explicit Cache(Config config);
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] double scale() const noexcept { return scale_; }
    [[nodiscard]] double mscale() const noexcept { return mscale_; }
    [[nodiscard]] double amplitude() const noexcept {
        return config_.apply_mscale ? mscale_ : 1.0;
    }
    [[nodiscard]] std::span<const double> frequencies() const noexcept { return frequencies_; }
    [[nodiscard]] std::size_t table_bytes() const noexcept {
        return config_.target_ctx * 2 * stride_ * sizeof(float);
    }
    [[nodiscard]] Row row(std::size_t position) const;

private:
    struct Deleter {
        void operator()(float* ptr) const noexcept;
    };
    Config config_;
    double scale_;
    double mscale_;
    std::size_t stride_;
    std::vector<double> frequencies_;
    std::unique_ptr<float[], Deleter> table_;
};

// True only if this build, CPU and OS support the AVX2/FMA kernel.
[[nodiscard]] bool avx2_available() noexcept;

// Dense [tokens][num_heads][head_dim] spans must alias exactly or be disjoint.
// Validation of shapes, overlap, backend and all positions precedes any writes.
void rotate(const Cache&, const Batch&, std::span<const float> src, std::span<float> dst,
            Backend = Backend::automatic);
void rotate(const Cache&, const Batch&, std::span<const BFloat16> src, std::span<BFloat16> dst,
            Backend = Backend::automatic);

inline void rotate_inplace(const Cache& cache, const Batch& batch, std::span<float> data,
                           Backend backend = Backend::automatic) {
    rotate(cache, batch, data, data, backend);
}
inline void rotate_inplace(const Cache& cache, const Batch& batch, std::span<BFloat16> data,
                           Backend backend = Backend::automatic) {
    rotate(cache, batch, data, data, backend);
}

// Independent FP64 phase evaluation with no FP32 table rounding.
void rotate_reference(const Cache&, const Batch&, std::span<const double> src,
                      std::span<double> dst);

} // namespace rope
