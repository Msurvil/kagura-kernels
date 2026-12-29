#pragma once

#include <atomic>
#include <cstddef>

namespace pe_tile {

// Worker slots [0, p_workers) are P, followed by the E slots.
struct Team {
    std::size_t p_workers;
    std::size_t e_workers;
    double ratio;
};

struct Tile {
    std::size_t begin;
    std::size_t rows;

    [[nodiscard]] constexpr std::size_t end() const noexcept { return begin + rows; }
    [[nodiscard]] constexpr bool empty() const noexcept { return rows == 0; }
};

class HeteroTileSplitter {
public:
    // Requires a nonempty team, positive alignment and finite ratio in [1, 4].
    HeteroTileSplitter(std::size_t rows, std::size_t row_align, Team team);

    // One contiguous range per slot. Excess or invalid slots get empty ranges.
    [[nodiscard]] Tile static_tile(std::size_t slot) const noexcept;

    // All slots steal from the same pool. Stop on an empty tile.
    [[nodiscard]] Tile claim(std::size_t slot) noexcept;

    // Only between jobs, after all workers have finished.
    void reset() noexcept { next_.store(0, std::memory_order_relaxed); }

private:
    [[nodiscard]] Tile range(std::size_t first, std::size_t last) const noexcept;

    std::size_t rows_;
    std::size_t align_;
    Team team_;
    std::size_t workers_;
    std::size_t blocks_;
    std::size_t p_blocks_;
    double p_fraction_;
    double e_fraction_;
    alignas(64) std::atomic<std::size_t> next_{0};
};

} // namespace pe_tile
