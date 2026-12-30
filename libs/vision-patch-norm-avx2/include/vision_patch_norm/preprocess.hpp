#pragma once

#include "vision_patch_norm/bfloat16.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vision_patch_norm {

// Packed RGB triplets. Row padding is allowed and the final row needs none.
struct Image {
    std::span<const std::uint8_t> pixels;
    int width{};
    int height{};
    std::size_t stride_bytes{};
};

// Pixel rectangle with an inclusive top-left corner. Filtering clamps
// independently to each rectangle, including when two rectangles overlap.
struct Roi {
    int x{};
    int y{};
    int width{};
    int height{};
};

enum class Filter { bilinear, bicubic };
enum class Backend { automatic, scalar, avx2 };

// All tiles share the same output dimensions and RGB channel statistics.
struct Options {
    int width{};
    int height{};
    int patch_size = 0; // Zero selects CHW. Otherwise both dimensions must be divisible.
    Filter filter = Filter::bicubic;
    std::array<float, 3> mean{};
    std::array<float, 3> stddev{1, 1, 1};
};

enum class Status {
    ok,
    invalid_argument,
    roi_out_of_bounds,
    size_overflow,
    insufficient_input,
    insufficient_output,
    insufficient_workspace,
    unsupported_backend
};

struct Requirements {
    Status status;
    std::size_t elements;        // Total output across all ROIs, for either type.
    std::size_t workspace_bytes; // Reused between ROIs, no alignment requirement.
};

// True when the compiled vector backend and CPU/OS AVX2 + FMA support coincide.
[[nodiscard]] bool avx2_available() noexcept;

[[nodiscard]] Requirements requirements(Image image, std::span<const Roi> tiles,
                                        const Options& options) noexcept;

// All spans must remain valid for the call. The two writable spans must be
// disjoint from each other and from all inputs. Errors leave output untouched.
// Output order is [tile, C, H, W] or [tile, patch_y, patch_x, C, P, P].
[[nodiscard]] Status preprocess(Image image, std::span<const Roi> tiles,
                                const Options& options, std::span<float> output,
                                std::span<std::byte> workspace,
                                Backend backend = Backend::automatic) noexcept;

[[nodiscard]] Status preprocess(Image image, std::span<const Roi> tiles,
                                const Options& options, std::span<BFloat16> output,
                                std::span<std::byte> workspace,
                                Backend backend = Backend::automatic) noexcept;

} // namespace vision_patch_norm
