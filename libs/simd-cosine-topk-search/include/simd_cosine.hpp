#pragma once

#include <cstddef>
#include <cstdint>

namespace simd_cosine {

enum class Backend { Auto, Scalar, AVX2 };

// AVX2 requires FMA and OS support for YMM state. Unsupported requests use Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

struct Neighbor {
    std::size_t id;
    float score;
};

// All arrays are contiguous, row-major and caller-owned. No alignment padding
// is required. Inputs must be finite. Output buffers must not overlap inputs.
// Normalize in place. All-zero rows stay zero.
void l2_normalize_rows_f32(float* data, std::size_t rows, std::size_t d,
                           Backend backend = Backend::Auto) noexcept;

// Write rows*d symmetric codes in [-127,127] and one scale per row.
// Reconstruct a component as codes[r*d+i] * scales[r]. Zero rows get scale 0.
void quantize_embeddings_i8(const float* data, std::size_t rows, std::size_t d,
                            std::int8_t* codes, float* scales,
                            Backend backend = Backend::Auto) noexcept;

// Exhaustive inner products. Normalize both tables first for cosine scores.
// Write q consecutive rows of min(k,n) neighbors, best first (lower ID wins
// ties). Return that row width. Empty dimensions/counts or k=0 do no work
// and return 0. The result buffer also serves as the only heap storage.
[[nodiscard]] std::size_t topk_cosine_search_f32(
    const float* database, const float* queries, std::size_t n, std::size_t q,
    std::size_t d, std::size_t k, Neighbor* results,
    Backend backend = Backend::Auto) noexcept;

// Same layout and ordering. Score the reconstructed, quantized vectors using
// the integer dot product and both per-row scales. No implicit normalization.
[[nodiscard]] std::size_t topk_cosine_search_i8(
    const std::int8_t* database, const float* db_scales,
    const std::int8_t* queries, const float* query_scales,
    std::size_t n, std::size_t q, std::size_t d, std::size_t k, Neighbor* results,
    Backend backend = Backend::Auto) noexcept;

} // namespace simd_cosine
