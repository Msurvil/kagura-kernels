#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace iq2xxs {

inline constexpr std::size_t block_size = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockIQ2XXS {
    std::uint16_t d; // IEEE binary16 bits
    std::uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2XXS) == 66 && offsetof(BlockIQ2XXS, qs) == 2);

// Symmetric activation format. Valid codes are -127..127 so PSIGNB is exact.
struct BlockQ8K {
    float d;
    std::int8_t qs[block_size];
};
static_assert(sizeof(BlockQ8K) == 260);

enum class Backend { automatic, scalar, avx2, avx_vnni };
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool available(Backend backend) noexcept;

// All buffers are caller-owned, disjoint, dense and row-major. Functions return
// false for invalid arguments or an unavailable explicitly requested backend.
// M is 1..8. K is a positive multiple of 256. x contains M*K finite floats.
[[nodiscard]] bool quantize_activations_q8k(const float* x, BlockQ8K* out,
    std::size_t M, std::size_t K, Backend backend = Backend::automatic) noexcept;

// w[N,K/256], qx[M,K/256], out[M,stride]. Zero stride means N.
// A larger stride lets workers write disjoint ranges of a shared output.
[[nodiscard]] bool matmul_2row_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx,
    std::size_t M, std::size_t N, std::size_t K, float* out,
    Backend backend = Backend::automatic, std::size_t stride = 0) noexcept;

[[nodiscard]] bool matmul_2row_m5_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx,
    std::size_t N, std::size_t K, float* out,
    Backend backend = Backend::automatic, std::size_t stride = 0) noexcept;

[[nodiscard]] bool matmul_1row_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx,
    std::size_t M, std::size_t N, std::size_t K, float* out,
    Backend backend = Backend::automatic, std::size_t stride = 0) noexcept;

// Gate and Up are each [N,K/256]. Write SiLU(gate*x) * (up*x) directly.
// The one-row variant is provided for like-for-like benchmarking.
enum class Tile { one_row, two_rows };
[[nodiscard]] bool swiglu_q8k(const BlockIQ2XXS* gate, const BlockIQ2XXS* up,
    const BlockQ8K* qx, std::size_t M, std::size_t N, std::size_t K, float* inter,
    Backend backend = Backend::automatic, std::size_t stride = 0,
    Tile tile = Tile::two_rows) noexcept;

struct ExpertView {
    std::size_t H, I;             // Both positive multiples of 256
    const BlockIQ2XXS* w13;       // [2*I,H/256], all Gate rows then all Up rows
    const BlockIQ2XXS* w2;        // [H,I/256]
};

struct Workspace {
    std::span<BlockQ8K> qx;       // M*H/256
    std::span<BlockQ8K> qinter;   // M*I/256
    std::span<float> inter;       // M*I
};

// x_f32 and out_f32 are [M,H]. No heap allocation or internal threads.
[[nodiscard]] bool fused_expert_2row(ExpertView expert, const float* x_f32,
    std::size_t M, float* out_f32, Workspace workspace,
    Backend backend = Backend::automatic) noexcept;

} // namespace iq2xxs
