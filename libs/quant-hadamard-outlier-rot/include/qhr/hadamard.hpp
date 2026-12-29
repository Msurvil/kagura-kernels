#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace qhr {

enum class Backend { automatic, scalar, avx2 };

// Includes build support, CPU features and OS support for saving YMM state.
[[nodiscard]] bool avx2_available() noexcept;

// Reusable in-place rotation of a single row. A zero block size means the
// whole row. Each block must have power-of-two length and exactly tile it.
template<class T>
class Plan {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);

public:
    // A missing seed selects plain FWHT. Zero is a valid randomization seed.
    explicit Plan(std::size_t dimension, std::size_t block_size = 0,
                  std::optional<std::uint64_t> seed = std::nullopt,
                  Backend backend = Backend::automatic);

    [[nodiscard]] std::size_t dimension() const noexcept { return dimension_; }
    [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] Backend backend() const noexcept { return backend_; }

    // Row convention, with S the sign diagonal and H the normalized blocks.
    void forward(std::span<T> row) const; // x S H
    void inverse(std::span<T> row) const; // x H S

private:
    void apply(std::span<T> row, bool inverse) const;

    std::size_t dimension_;
    std::size_t block_size_;
    Backend backend_;
    T scale_;
    std::vector<T> signs_;
};

extern template class Plan<float>;
extern template class Plan<double>;

} // namespace qhr
