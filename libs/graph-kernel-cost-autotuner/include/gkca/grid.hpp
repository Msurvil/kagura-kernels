#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace gkca {

struct Schedule {
    std::uint32_t tile_m;
    std::uint32_t tile_n;
    std::uint32_t unroll;
    bool operator==(const Schedule&) const = default;
};

// Borrows three strictly increasing, positive axes. Unroll varies fastest.
class Grid {
public:
    using Axis = std::span<const std::uint32_t>;
    Grid(Axis tiles_m, Axis tiles_n, Axis unrolls);

    [[nodiscard]] std::uint32_t size() const noexcept { return size_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return lengths_[0]; }
    [[nodiscard]] Schedule at(std::uint32_t index) const;

private:
    friend class Search;
    [[nodiscard]] Schedule decode(std::uint32_t index) const noexcept;

    std::array<Axis, 3> axes_;
    std::array<std::uint32_t, 3> lengths_{};
    std::array<std::uint32_t, 3> strides_{};
    std::uint32_t size_ = 1;
};

} // namespace gkca
