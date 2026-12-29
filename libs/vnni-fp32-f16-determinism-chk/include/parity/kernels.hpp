#pragma once

#include "parity/formats.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace parity {
enum class Kernel { fp32, fp16, bf16, int8 };
enum class Backend { automatic, scalar, avx2, avx_vnni };
struct Execution {
    Backend backend = Backend::automatic;
    std::size_t threads = 1;
};

bool available(Kernel, Backend) noexcept;
Backend resolve_backend(Kernel, Backend = Backend::automatic);
std::string_view name(Kernel) noexcept;
std::string_view name(Backend) noexcept;

inline constexpr std::size_t block_size = 32;
struct WeightBlock {
    std::array<std::int8_t, block_size> values{};
    float scale{};
};
struct ActivationBlock {
    std::array<std::uint8_t, block_size> values{};
    float scale{};
};
constexpr std::size_t blocks_for(std::size_t k) noexcept {
    return k / block_size + (k % block_size != 0);
}

// Pack one row per call. The last block is padded with encoded zeros.
void pack_weights(std::span<const float>, std::span<WeightBlock>);
void pack_activations(std::span<const float>, std::span<ActivationBlock>);

// Raw, uncentered integer dot over all 32 lanes.
std::int32_t dot_i32(std::span<const std::int8_t, block_size>,
                     std::span<const std::uint8_t, block_size>,
                     Backend = Backend::automatic);

double gold_dot(std::span<const float>, std::span<const float>);
float dot(std::span<const float>, std::span<const float>, Backend = Backend::automatic);
float dot(std::span<const Fp16>, std::span<const Fp16>, Backend = Backend::automatic);
float dot(std::span<const Bf16>, std::span<const Bf16>, Backend = Backend::automatic);
float dot(std::span<const WeightBlock>, std::span<const ActivationBlock>,
          Backend = Backend::automatic);

// Dense row-major matrix. Output length is M and input vector length is K
// (in blocks for int8). Output storage must be disjoint from both inputs.
void gold_gemv(std::span<const float>, std::span<const float>, std::span<double>);
void gemv(std::span<const float>, std::span<const float>, std::span<float>, Execution = {});
void gemv(std::span<const Fp16>, std::span<const Fp16>, std::span<float>, Execution = {});
void gemv(std::span<const Bf16>, std::span<const Bf16>, std::span<float>, Execution = {});
void gemv(std::span<const WeightBlock>, std::span<const ActivationBlock>,
          std::span<float>, Execution = {});
} // namespace parity
