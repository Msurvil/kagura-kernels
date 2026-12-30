#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace graph_tiling {

struct Matmul {
    std::uint32_t m, n, k;
    std::uint32_t element_bytes = 4;
};

// A single valid convolution. Height and width describe the output.
struct Conv2D {
    std::uint32_t height, width, in_channels, out_channels;
    std::uint32_t kernel_h, kernel_w;
    std::uint32_t stride_h = 1, stride_w = 1;
    std::uint32_t element_bytes = 4;
};

struct CacheHierarchy {
    std::array<std::uint64_t, 3> bytes{32 * 1024, 256 * 1024, 8 * 1024 * 1024};
    std::uint32_t line_bytes = 64;
    std::uint32_t usable_percent = 80;
};

// Matmul maps to (1, M, N, K). Convolution maps to (OH, OW, OC, IC).
struct Tile {
    std::uint32_t h, w, n, k;
    bool operator==(const Tile&) const = default;
};

struct Estimate {
    Tile tile;
    std::uint64_t footprint_bytes; // Peak resident data for one tile.
    std::uint64_t line_fills;      // Cold fills over the entire nest.
    bool operator==(const Estimate&) const = default;
};

struct Level {
    std::uint64_t budget_bytes;
    Estimate blocked;
    Estimate sequential; // Contiguous runs of the original loop order.
    bool operator==(const Level&) const = default;
};

enum class Status {
    ok, invalid_shape, invalid_element_size, invalid_cache, overflow, insufficient_cache
};

struct Plan {
    Status status = Status::invalid_shape;
    Tile extent{};
    std::array<Level, 3> levels{}; // L1, L2, L3

    explicit operator bool() const noexcept { return status == Status::ok; }
    bool operator==(const Plan&) const = default;
};

[[nodiscard]] Plan solve(Matmul op, CacheHierarchy cache = {}) noexcept;
[[nodiscard]] Plan solve(Conv2D op, CacheHierarchy cache = {}) noexcept;

} // namespace graph_tiling
