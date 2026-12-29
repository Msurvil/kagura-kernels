#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace dual_moe {

inline constexpr int hidden = 5120;
inline constexpr int intermediate = 2304;
inline constexpr int max_m = 8;
inline constexpr int mx_bytes = 17;
inline constexpr int iq_bytes = 50;
inline constexpr int mx_width = 32;
inline constexpr int iq_width = 256;

enum class Projection { up, down };
enum class Packing { adjacent, split_halves };

struct Shape {
    int m = 1;         // Input vectors per route.
    int routes = 1;    // Independent selections, possibly repeated.
    int experts = 1;   // Total physical slots.
    int n_core = 1;    // First IQ1_S slot.
    Projection projection = Projection::up;
    Packing packing = Packing::adjacent;
    bool broadcast = false; // All routes read the same [m, columns] input.

    [[nodiscard]] constexpr int columns() const noexcept {
        return projection == Projection::up ? hidden : intermediate;
    }
    [[nodiscard]] constexpr int rows() const noexcept {
        return projection == Projection::up ? intermediate : hidden;
    }
    [[nodiscard]] constexpr int mx_stride() const noexcept {
        return columns() / mx_width * mx_bytes;
    }
    [[nodiscard]] constexpr int iq_stride() const noexcept {
        return columns() / iq_width * iq_bytes;
    }
};

inline constexpr std::size_t mx_matrix_bytes = hidden * intermediate / mx_width * mx_bytes;
inline constexpr std::size_t iq_matrix_bytes = hidden * intermediate / iq_width * iq_bytes;

// Non-owning. Use host addresses for the CPU and device addresses for CUDA.
// Each matrix is [rows, columns] in packed row-major order.
struct Batch {
    Shape shape;
    const std::uint8_t* mx = nullptr; // [n_core] matrices
    const std::uint8_t* iq = nullptr; // [experts - n_core] matrices
    const float* input = nullptr;    // [broadcast ? 1 : routes, m, columns]
    float* output = nullptr;         // [routes, m, rows], disjoint from all inputs
    const int* slots = nullptr;      // [routes], null selects slot r for route r
};

// Checks metadata and required pointers without dereferencing them.
// An explicit slot outside [0, experts) produces a zero vector.
[[nodiscard]] bool valid(const Batch& batch) noexcept;

// Both return false without writing on invalid metadata. The oracle expands
// one block at a time and accumulates in double. gemv_cpu models warp sums.
[[nodiscard]] bool reference(const Batch& batch) noexcept;
[[nodiscard]] bool gemv_cpu(const Batch& batch) noexcept;

// Decode a single 17-byte or 50-byte little-endian block, respectively.
[[nodiscard]] std::array<float, mx_width> decode_mxfp4(
    const std::uint8_t* block, Packing packing = Packing::adjacent) noexcept;
[[nodiscard]] std::array<float, iq_width> decode_iq1_s(const std::uint8_t* block) noexcept;

} // namespace dual_moe
