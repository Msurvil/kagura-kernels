#include <dual_moe/cuda.hpp>

#include "lane.hpp"

namespace dual_moe {
namespace {

constexpr int warps = 8;
static_assert(hidden % warps == 0 && intermediate % warps == 0);
static_assert(hidden % iq_width == 0 && intermediate % iq_width == 0);

// Skew every 32 floats by one bank. Adjacent pairs and strided groups of
// eight then read distinct banks in each warp.
struct SharedInput {
    float* data;

    __device__ float& operator[](int i) const {
        return data[i + i / 32];
    }
};

__global__ void mixed_gemv(Batch batch, int k, int n) {
    const int r = blockIdx.y;
    const int m = blockIdx.z;
    const int slot = batch.slots ? batch.slots[r] : r;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps + threadIdx.x / 32;
    const std::size_t index = std::size_t(r) * batch.shape.m + m;
    float* out = batch.output + index * n + row;
    // These predicates are CTA-uniform, including the early exit.
    if (slot < 0 || slot >= batch.shape.experts) {
        if (lane == 0) {
            *out = 0;
        }
        return;
    }

    extern __shared__ float buffer[];
    const SharedInput x{buffer};
    const float* input = batch.input + (batch.shape.broadcast ? m : index) * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        x[i] = input[i];
    }
    __syncthreads();

    float sum;
    if (slot < batch.shape.n_core) {
        const auto* weights = batch.mx + slot * mx_matrix_bytes + row * (k / mx_width * mx_bytes);
        sum = batch.shape.packing == Packing::adjacent
            ? detail::mx_lane<false>(weights, x, k, lane)
            : detail::mx_lane<true>(weights, x, k, lane);
    } else {
        const auto* weights = batch.iq + (slot - batch.shape.n_core) * iq_matrix_bytes
                            + row * (k / iq_width * iq_bytes);
        sum = detail::iq_lane(weights, x, k, lane);
    }
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    }
    if (lane == 0) {
        *out = sum;
    }
}

} // namespace

cudaError_t check_kernel(cudaFuncAttributes& attributes) noexcept {
    const auto status = cudaFuncGetAttributes(&attributes, mixed_gemv);
    if (status != cudaSuccess) {
        return status;
    }
    return attributes.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

cudaError_t gemv_cuda(const Batch& batch, cudaStream_t stream) noexcept {
    if (!valid(batch)) {
        return cudaErrorInvalidValue;
    }
    const Shape& s = batch.shape;
    const dim3 grid(s.rows() / warps, s.routes, s.m);
    const std::size_t shared = (s.columns() + s.columns() / 32) * sizeof(float);
    mixed_gemv<<<grid, warps * 32, shared, stream>>>(batch, s.columns(), s.rows());
    return cudaGetLastError();
}

} // namespace dual_moe
