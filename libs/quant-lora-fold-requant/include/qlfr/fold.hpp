#pragma once

#include "qlfr/quant.hpp"

namespace qlfr {

struct Matrix {
    std::size_t rows;
    std::size_t cols;
    Format format;
    std::span<const std::uint8_t> data;
};

struct Output {
    Format format;
    std::span<std::uint8_t> data;
};

struct Adapter {
    std::size_t rank;
    float alpha;
    std::span<const float> b; // rows x rank
    std::span<const float> a; // rank x cols
};

enum class Kernel { automatic, scalar, avx2_fma };

struct Options {
    std::size_t tile_rows = 32;
    Kernel kernel = Kernel::automatic;
};

struct Metrics {
    double cosine{};
    double max_abs_error{};
    double sqnr_before_db{}; // unmodified base vs merged reference
    double sqnr_db{};        // quantized output vs merged reference
    double sqnr_delta_db{};
    std::size_t peak_scratch_bytes{};
};

struct Result {
    Status status;
    Metrics metrics{};
    [[nodiscard]] explicit operator bool() const noexcept { return status == Status::ok; }
};

[[nodiscard]] bool avx2_fma_available() noexcept;

// Number of FP32 elements. If rows <= tile_rows, only one block is needed.
// Zero means an invalid or overflowing shape.
[[nodiscard]] std::size_t scratch_elements(std::size_t rows, std::size_t cols,
                                           std::size_t tile_rows = 32) noexcept;

// Exact in-place output is allowed for like formats. On a numeric error,
// previously completed blocks may already have been written.
[[nodiscard]] Result fold(Matrix base, std::span<const Adapter> adapters, Output output,
                          std::span<float> scratch, Options options = {}) noexcept;

// Uses the same codecs, arithmetic and metrics as fold. Only scratch is written.
[[nodiscard]] Result estimate(Matrix base, std::span<const Adapter> adapters, Format target,
                              std::span<float> scratch, Options options = {}) noexcept;

} // namespace qlfr
