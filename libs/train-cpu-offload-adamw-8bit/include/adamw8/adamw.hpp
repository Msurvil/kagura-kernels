#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace adamw8 {

enum class Mapping { power, linear, dynamic };
enum class Backend { automatic, scalar, avx2 };
enum class Rounding { nearest_even, stochastic };

[[nodiscard]] bool avx2_available() noexcept;

struct Options {
    float learning_rate = 1.0e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1.0e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 0.0f;  // Zero disables global L2 clipping.
};

struct Config {
    Options adam{};
    std::size_t block_size = 256;
    std::size_t threads = 1;  // Includes the calling thread.
    Mapping mapping = Mapping::power;
    Backend backend = Backend::automatic;
    Rounding rounding = Rounding::nearest_even;
    std::uint64_t seed = 0;
};

struct BFloat16 {
    std::uint16_t bits{};

    [[nodiscard]] constexpr float value() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    [[nodiscard]] static constexpr BFloat16 from_float(float x) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(x);
        return round(x, static_cast<std::uint16_t>(0x7fffu + ((u >> 16) & 1u)));
    }

    // A uniform random offset in [0,65535] produces stochastic rounding.
    [[nodiscard]] static constexpr BFloat16 round(float x, std::uint16_t offset) noexcept {
        const auto u = std::bit_cast<std::uint32_t>(x);
        if ((u & 0x7fffffffu) > 0x7f800000u)
            return {static_cast<std::uint16_t>((u >> 16) | 0x40u)};
        return {static_cast<std::uint16_t>((u + offset) >> 16)};
    }
};
static_assert(sizeof(BFloat16) == 2);

struct Scales {
    float m, v;
};

// Each block owns two exact FP32 maxima and a packed sequence of byte codes.
class Moments {
public:
    explicit Moments(std::size_t count, std::size_t block_size = 256,
                     Mapping mapping = Mapping::power);
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] std::size_t blocks() const noexcept;
    [[nodiscard]] std::size_t state_bytes() const noexcept { return m_.size() + v_.size(); }
    [[nodiscard]] Scales scales(std::size_t block) const;
    void store(std::span<const float> m, std::span<const float> v);
    void load(std::span<float> m, std::span<float> v) const;

private:
    friend class AdamW8;
    std::size_t count_, block_size_;
    Mapping mapping_;
    std::vector<std::uint8_t> m_, v_;
};

class AdamW8 {
public:
    explicit AdamW8(std::size_t count, Config config = {});
    ~AdamW8();
    AdamW8(const AdamW8&) = delete;
    AdamW8& operator=(const AdamW8&) = delete;

    // Inputs have exactly moments().size() elements and do not overlap. Calls are synchronous.
    void step(std::span<float> weights, std::span<const float> gradients);
    void step(std::span<BFloat16> weights, std::span<const float> gradients);
    [[nodiscard]] const Moments& moments() const noexcept;
    [[nodiscard]] std::uint64_t steps() const noexcept;
    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t threads() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Unquantized serial FP32 reference.
class AdamW32 {
public:
    explicit AdamW32(std::size_t count, Options options = {});
    void step(std::span<float> weights, std::span<const float> gradients);
    [[nodiscard]] std::span<const float> first() const noexcept { return m_; }
    [[nodiscard]] std::span<const float> second() const noexcept { return v_; }
    [[nodiscard]] std::size_t state_bytes() const noexcept { return (m_.size() + v_.size()) * sizeof(float); }
    [[nodiscard]] std::uint64_t steps() const noexcept { return steps_; }

private:
    Options options_;
    std::vector<float> m_, v_;
    std::uint64_t steps_{};
};

} // namespace adamw8
