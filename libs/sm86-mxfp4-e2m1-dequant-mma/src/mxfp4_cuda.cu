#include "mxfp4/mxfp4_cuda.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace mxfp4 {
namespace {

__device__ __constant__ float kE2M1Lut[16] = {
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
    -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};

__device__ __forceinline__ float e8m0_scale(const std::uint8_t exponent) {
  // The integer construction is branchless for all normal E8M0 values. The
  // endpoint masks preserve the OCP mathematical values at e=0 and e=255.
  const unsigned e = static_cast<unsigned>(exponent);
  const unsigned zero = static_cast<unsigned>(e == 0U);
  const unsigned full = static_cast<unsigned>(e == 255U);
  const unsigned normal_bits = e << 23U;
  const unsigned bits = (normal_bits & ~((0U - zero) | (0U - full))) |
                        ((0x00400000U & (0U - zero)) |
                         (0x7f800000U & (0U - full)));
  return __int_as_float(static_cast<int>(bits));
}

__device__ __forceinline__ float decode_mxfp4(const BlockMXFP4& block,
                                               const unsigned index) {
  const unsigned packed = block.data[index >> 1U];
  const unsigned code = (packed >> ((index & 1U) << 2U)) & 0x0fU;
  return e8m0_scale(block.scale) * kE2M1Lut[code];
}

__device__ __forceinline__ __half decode_half(const BlockMXFP4& block,
                                               const unsigned index) {
  return __float2half_rn(decode_mxfp4(block, index));
}

__device__ __forceinline__ std::uint16_t decode_bf16_bits(const BlockMXFP4& block,
                                                           const unsigned index) {
  // BF16 uses the same dequantized register value. Round-to-nearest-even is
  // expressed with integer bit operations so this path does not need a helper
  // library or a local-memory conversion temporary.
  const unsigned bits = static_cast<unsigned>(__float_as_uint(decode_mxfp4(block, index)));
  const unsigned rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(rounded >> 16U);
}

// This helper documents the exact Ampere instruction used by the prefill
// path. The WMMA fragment interface below emits the same instruction while
// handling the lane fragment mapping for row-major A and column-major B.
__device__ __forceinline__ void mma_sync_m16n8k16_fp16(float (&d)[4],
                                                       const unsigned (&a)[4],
                                                       const unsigned (&b)[2],
                                                       const float (&c)[4]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                 "r"(b[0]), "r"(b[1]),
                 "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ void gemv_kernel(const float* __restrict__ activations,
                            const BlockMXFP4* __restrict__ weights,
                            float* __restrict__ output,
                            const unsigned M,
                            const unsigned H,
                            const unsigned I) {
  const unsigned lane = threadIdx.x & 31U;
  const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5U;
  const unsigned output_count = M * H;
  if (warp >= output_count) return;
  const unsigned m = warp / H;
  const unsigned h = warp - m * H;
  const unsigned blocks_per_row = I >> 5U;
  float sum = 0.0F;
  const BlockMXFP4* row = weights + h * blocks_per_row;
  for (unsigned k = lane; k < I; k += 32U) {
    const BlockMXFP4& block = row[k >> 5U];
    sum += activations[m * I + k] * decode_mxfp4(block, k & 31U);
  }
  for (unsigned offset = 16U; offset != 0U; offset >>= 1U) {
    sum += __shfl_down_sync(0xffffffffU, sum, offset);
  }
  if (lane == 0U) output[m * H + h] = sum;
}

__global__ void prefill_kernel(const float* __restrict__ activations,
                               const BlockMXFP4* __restrict__ weights,
                               float* __restrict__ output,
                               const unsigned M,
                               const unsigned H,
                               const unsigned I) {
  namespace wmma = nvcuda::wmma;
  const unsigned tile = blockIdx.x;
  const unsigned tiles_n = (H + 15U) / 16U;
  const unsigned tile_m = tile / tiles_n;
  const unsigned tile_n = tile - tile_m * tiles_n;
  const unsigned lane = threadIdx.x & 31U;
  const unsigned row0 = tile_m * 16U;
  const unsigned col0 = tile_n * 16U;
  if (row0 >= M || col0 >= H) return;

  __shared__ __half a_tile[16 * 16];
  __shared__ __half b_tile[16 * 16];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0F);
  const unsigned blocks_per_row = I >> 5U;
  for (unsigned k0 = 0; k0 < I; k0 += 16U) {
    for (unsigned index = lane; index < 16U * 16U; index += 32U) {
      const unsigned r = index >> 4U;
      const unsigned k = index & 15U;
      const unsigned source_r = row0 + r;
      a_tile[index] = (source_r < M) ? __float2half_rn(activations[source_r * I + k0 + k])
                                     : __float2half(0.0F);
    }
    for (unsigned index = lane; index < 16U * 16U; index += 32U) {
      const unsigned n = index >> 4U;
      const unsigned k = index & 15U;
      const unsigned source_n = col0 + n;
      if (source_n < H) {
        const BlockMXFP4& block = weights[source_n * blocks_per_row + ((k0 + k) >> 5U)];
        b_tile[index] = decode_half(block, (k0 + k) & 31U);
      } else {
        b_tile[index] = __float2half(0.0F);
      }
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::load_matrix_sync(a_frag, a_tile, 16);
    wmma::load_matrix_sync(b_frag, b_tile, 16);
    wmma::mma_sync(acc, a_frag, b_frag, acc);
    __syncthreads();
  }
  wmma::store_matrix_sync(output + row0 * H + col0, acc, H, wmma::mem_row_major);
}

__global__ void scalar_gemm_kernel(const float* __restrict__ activations,
                                   const BlockMXFP4* __restrict__ weights,
                                   float* __restrict__ output,
                                   const unsigned M,
                                   const unsigned H,
                                   const unsigned I) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= M * H) return;
  const unsigned m = index / H;
  const unsigned h = index - m * H;
  const unsigned blocks_per_row = I >> 5U;
  const BlockMXFP4* row = weights + h * blocks_per_row;
  float sum = 0.0F;
  for (unsigned k = 0; k < I; ++k) {
    sum += activations[m * I + k] * decode_mxfp4(row[k >> 5U], k & 31U);
  }
  output[index] = sum;
}

__global__ void dequantize_fp16_kernel(const BlockMXFP4* __restrict__ blocks,
                                       std::uint16_t* __restrict__ values,
                                       const unsigned count) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count * 32U) return;
  values[index] = __half_as_ushort(decode_half(blocks[index >> 5U], index & 31U));
}

__global__ void dequantize_bf16_kernel(const BlockMXFP4* __restrict__ blocks,
                                       std::uint16_t* __restrict__ values,
                                       const unsigned count) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count * 32U) return;
  values[index] = decode_bf16_bits(blocks[index >> 5U], index & 31U);
}

} // namespace

void launch_gemv(const float* activations,
                 const BlockMXFP4* weights,
                 float* output,
                 const std::size_t M,
                 const std::size_t H,
                 const std::size_t I,
                 void* stream) noexcept {
  if (M == 0U || H == 0U || I == 0U || I % kBlockValues != 0U) return;
  const unsigned warps = static_cast<unsigned>(M * H);
  const unsigned threads = 128U;
  const unsigned blocks = (warps * 32U + threads - 1U) / threads;
  gemv_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      activations, weights, output, static_cast<unsigned>(M), static_cast<unsigned>(H),
      static_cast<unsigned>(I));
}

void launch_prefill(const float* activations,
                    const BlockMXFP4* weights,
                    float* output,
                    const std::size_t M,
                    const std::size_t H,
                    const std::size_t I,
                    void* stream) noexcept {
  if (M == 0U || H == 0U || I == 0U || I % kBlockValues != 0U) return;
  if (M % 16U != 0U || H % 16U != 0U) {
    const unsigned count = static_cast<unsigned>(M * H);
    scalar_gemm_kernel<<<(count + 127U) / 128U, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        activations, weights, output, static_cast<unsigned>(M), static_cast<unsigned>(H),
        static_cast<unsigned>(I));
    return;
  }
  const unsigned tiles_m = static_cast<unsigned>((M + 15U) / 16U);
  const unsigned tiles_n = static_cast<unsigned>((H + 15U) / 16U);
  prefill_kernel<<<tiles_m * tiles_n, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      activations, weights, output, static_cast<unsigned>(M), static_cast<unsigned>(H),
      static_cast<unsigned>(I));
}

void launch_dequantize_fp16(const BlockMXFP4* blocks,
                            std::uint16_t* values,
                            const std::size_t block_count,
                            void* stream) noexcept {
  if (block_count == 0U || block_count > std::numeric_limits<unsigned>::max() / 32U) return;
  const unsigned count = static_cast<unsigned>(block_count);
  const unsigned total = count * 32U;
  dequantize_fp16_kernel<<<(total + 255U) / 256U, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      blocks, values, count);
}

void launch_dequantize_bf16(const BlockMXFP4* blocks,
                            std::uint16_t* values,
                            const std::size_t block_count,
                            void* stream) noexcept {
  if (block_count == 0U || block_count > std::numeric_limits<unsigned>::max() / 32U) return;
  const unsigned count = static_cast<unsigned>(block_count);
  const unsigned total = count * 32U;
  dequantize_bf16_kernel<<<(total + 255U) / 256U, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      blocks, values, count);
}

} // namespace mxfp4

