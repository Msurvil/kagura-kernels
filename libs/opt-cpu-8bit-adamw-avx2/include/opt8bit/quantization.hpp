#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace opt8bit {

inline constexpr std::size_t block_size = 256;
constexpr std::size_t block_count(std::size_t n) noexcept {
    return n / block_size + (n % block_size != 0);
}

enum class Moment { momentum, variance };

class Codebook {
public:
    using Table = std::array<float, 256>;

    explicit Codebook(Moment kind) noexcept;
    constexpr const Table& values() const noexcept { return values_; }
    constexpr const Table& lower_bounds() const noexcept { return lower_; }
    constexpr std::uint8_t zero() const noexcept { return zero_; }

    // Nearest normalized level. Midpoint ties go to the larger level.
    std::uint8_t encode(float normalized) const noexcept;
    float decode(std::uint8_t code, float scale) const noexcept {
        return values_[code] * scale;
    }

private:
    Table values_{};
    Table lower_{};
    std::uint8_t zero_;
};

const Codebook& codebook(Moment kind) noexcept;

struct MomentView {
    std::span<const std::uint8_t> codes;
    std::span<const float> scales;
    Moment kind;

    float at(std::size_t index) const;
    std::size_t bytes() const noexcept { return codes.size_bytes() + scales.size_bytes(); }
};

} // namespace opt8bit
