#include <kld_lora/cuda.hpp>
#include "math.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace kld_lora::cuda {
namespace {
constexpr int threads = 256;
constexpr int slots = 128;
constexpr int tile = 16;
static_assert(norm_workspace_size == threads);

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<bool maximum>
__device__ __forceinline__ double combine(double a, double b) {
    if constexpr (maximum) return fmax(a, b);
    return a + b;
}

template<bool maximum>
__device__ __forceinline__ double warp_reduce(double x) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        x = combine<maximum>(x, __shfl_down_sync(0xffffffffu, x, offset));
    return x;
}

// Broadcast the reduction to the entire CTA. The last barrier allows a
// subsequent reduction to reuse shared storage without a read/write race.
template<bool maximum = false>
__device__ __forceinline__ double reduce(double x) {
    __shared__ double warps[threads / 32];
    const int tid = threadIdx.x;
    x = warp_reduce<maximum>(x);
    if (tid % 32 == 0) warps[tid / 32] = x;
    __syncthreads();
    if (tid < 32) {
        x = tid < threads / 32 ? warps[tid] : (maximum ? -DBL_MAX : 0.0);
        x = warp_reduce<maximum>(x);
        if (tid == 0) warps[0] = x;
    }
    __syncthreads();
    x = warps[0];
    __syncthreads();
    return x;
}

__device__ __forceinline__ unsigned hash_id(int token) {
    return (static_cast<unsigned>(token) * 2654435769u) >> 25;
}

__device__ __forceinline__ double lookup(int token, const int* keys, const double* values,
                                         double other) {
    unsigned i = hash_id(token);
    while (keys[i] != -1) {
        if (keys[i] == token) return values[i];
        i = (i + 1) & (slots - 1);
    }
    return other;
}

template<Loss L>
__global__ void divergence(int vocab, double temperature, const float* logits,
                           Teacher teacher, double* losses, float* grad) {
    __shared__ int keys[slots];
    __shared__ double values[slots];
    const int tid = threadIdx.x;
    const std::size_t row = blockIdx.x;
    const std::size_t offset = row * vocab;
    const auto size = static_cast<std::size_t>(vocab);
    const int omitted = vocab - top_k;
    const double other = omitted ? detail::support<L>(double(teacher.tail[row]) / omitted) : 0;
    if (tid < slots) keys[tid] = -1;
    __syncthreads();

    // A half-full, per-row shared table handles unsorted IDs without ever
    // materializing a [rows, vocab] teacher or scanning 64 entries per token.
    double mass = 0;
    if (tid < top_k) {
        const auto j = row * top_k + tid;
        mass = detail::support<L>(teacher.probs[j]);
        const int token = teacher.ids[j];
        unsigned i = hash_id(token);
        while (atomicCAS(keys + i, -1, token) != -1) i = (i + 1) & (slots - 1);
        values[i] = mass;
    }
    const double inv_mass = 1.0 / (reduce(mass) + other * omitted);
    double maximum = -DBL_MAX;
    for (std::size_t i = tid; i < size; i += threads)
        maximum = fmax(maximum, double(logits[offset + i]));
    maximum = reduce<true>(maximum);
    double z = 0;
    for (std::size_t i = tid; i < size; i += threads)
        z += exp(detail::shifted(logits[offset + i], maximum, temperature));
    const double log_z = log(reduce(z));

    double loss = 0, center = 0;
    for (std::size_t i = tid; i < size; i += threads) {
        const double lp = detail::shifted(logits[offset + i], maximum, temperature) - log_z;
        const double p = exp(lp);
        const double q = lookup(static_cast<int>(i), keys, values, other) * inv_mass;
        const auto part = detail::term<L>(p, lp, q);
        loss += part.loss;
        center += part.score;
        if constexpr (L == Loss::ForwardKL) {
            const double g = (p - q) / temperature;
            grad[offset + i] = static_cast<float>(fmin(double(FLT_MAX), fmax(-double(FLT_MAX), g)));
        }
    }
    loss = reduce(loss);
    if (tid == 0) losses[row] = fmin(DBL_MAX, fmax(0.0, loss));

    if constexpr (L != Loss::ForwardKL) {
        // Recompute after centering to keep softmax and scores in FP64 without
        // using global scratch. For reverse KL the center equals the loss.
        if constexpr (L == Loss::ReverseKL) center = loss;
        else center = reduce(center);
        for (std::size_t i = tid; i < size; i += threads) {
            const double lp = detail::shifted(logits[offset + i], maximum, temperature) - log_z;
            const double p = exp(lp);
            const double q = lookup(static_cast<int>(i), keys, values, other) * inv_mass;
            const double score = detail::term<L>(p, lp, q).score;
            const double g = detail::derivative<L>(p, q, score, center, temperature);
            grad[offset + i] = static_cast<float>(fmin(double(FLT_MAX), fmax(-double(FLT_MAX), g)));
        }
    }
}

template<bool trans_left, bool trans_right>
__device__ __forceinline__ float product(const float* left, const float* right,
                                        std::size_t m, std::size_t n, std::size_t k,
                                        std::size_t row, std::size_t col) {
    // Load both operands coalesced. Padding avoids bank conflicts on transpose.
    __shared__ float a[tile][tile + 1], b[tile][tile + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    float sum = 0;
    for (std::size_t start = 0; start < k; start += tile) {
        if constexpr (trans_left)
            a[x][y] = row + x < m && start + y < k ? left[(start + y)*m + row + x] : 0;
        else
            a[y][x] = row + y < m && start + x < k ? left[(row + y)*k + start + x] : 0;
        if constexpr (trans_right)
            b[x][y] = col + y < n && start + x < k ? right[(col + y)*k + start + x] : 0;
        else
            b[y][x] = col + x < n && start + y < k ? right[(start + y)*n + col + x] : 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < tile; ++i) sum += a[y][i] * b[i][x];
        __syncthreads();
    }
    return sum;
}

// Y and dX each combine two products in registers. No dense BA update.
template<bool left_t, bool right_t, bool paired>
__global__ void matmul(const float* a, const float* b, float* out, int m, int n, int k,
                       float alpha, bool accumulate, const float* c, const float* d,
                       int r, float beta) {
    const auto columns = (std::size_t(n) + tile - 1) / tile;
    const auto tiles = columns * ((std::size_t(m) + tile - 1) / tile);
    for (std::size_t i = blockIdx.x; i < tiles; i += gridDim.x) {
        const auto row = (i / columns) * tile, col = (i % columns) * tile;
        float result = alpha * product<left_t, right_t>(a, b, m, n, k, row, col);
        if constexpr (paired)
            result += beta * product<left_t, right_t>(c, d, m, n, r, row, col);
        const auto y = row + threadIdx.y, x = col + threadIdx.x;
        if (y < std::size_t(m) && x < std::size_t(n)) {
            const auto j = y * n + x;
            out[j] = accumulate ? result + out[j] : result;
        }
    }
}

template<bool left_t, bool right_t, bool paired = false>
void multiply(cudaStream_t stream, const float* a, const float* b, float* out,
              int m, int n, int k, float alpha = 1, bool accumulate = false,
              const float* c = nullptr, const float* d = nullptr, int r = 0, float beta = 1) {
    const auto tiles = ((std::size_t(m) + tile - 1) / tile) * ((std::size_t(n) + tile - 1) / tile);
    const unsigned blocks = tiles > 65535 ? 65535u : static_cast<unsigned>(tiles);
    matmul<left_t, right_t, paired><<<blocks, dim3(tile, tile), 0, stream>>>(
        a, b, out, m, n, k, alpha, accumulate, c, d, r, beta);
    check(cudaGetLastError());
}

__global__ void partial_norm(const float* grad, std::size_t count, double scale, double* sums) {
    double sum = 0;
    for (std::size_t i = blockIdx.x * threads + threadIdx.x; i < count; i += gridDim.x * threads) {
        const double g = grad[i] * scale;
        sum += g * g;
    }
    sum = reduce(sum);
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

__global__ void finish_norm(double* sums, unsigned blocks) {
    const double sum = reduce(threadIdx.x < blocks ? sums[threadIdx.x] : 0.0);
    if (threadIdx.x == 0) sums[0] = sqrt(sum);
}

__global__ void update(detail::Update u, std::size_t count, float* params,
                       const float* grad, float* m, float* v, const double* norm) {
    const double clip = detail::clip_factor(u.limit, norm[0]);
    for (std::size_t i = blockIdx.x * threads + threadIdx.x; i < count; i += gridDim.x * threads)
        detail::update_one(u, clip, params[i], grad[i], m[i], v[i]);
}

template<class Kernel>
void verify(Kernel kernel, const char* name) {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, kernel));
    if (attributes.localSizeBytes != 0)
        throw std::runtime_error(std::string(name) + " uses " +
                                 std::to_string(attributes.localSizeBytes) + " bytes of local memory");
}
} // namespace

void verify_no_local_memory() {
    verify(divergence<Loss::ForwardKL>, "ForwardKL");
    verify(divergence<Loss::ReverseKL>, "ReverseKL");
    verify(divergence<Loss::JSD>, "JSD");
    verify(matmul<false, true, false>, "hidden");
    verify(matmul<false, true, true>, "output");
    verify(matmul<false, false, false>, "dH");
    verify(matmul<true, false, false>, "dA/dB");
    verify(matmul<false, false, true>, "dX");
    verify(partial_norm, "partial norm");
    verify(finish_norm, "global norm");
    verify(update, "AdamW");
}

void distill(Distillation d, const float* logits, Teacher teacher, double* losses,
             float* grad, cudaStream_t stream) {
    detail::validate(d);
    switch (d.loss) {
    case Loss::ForwardKL:
        divergence<Loss::ForwardKL><<<d.rows, threads, 0, stream>>>(
            d.vocab, d.temperature, logits, teacher, losses, grad);
        break;
    case Loss::ReverseKL:
        divergence<Loss::ReverseKL><<<d.rows, threads, 0, stream>>>(
            d.vocab, d.temperature, logits, teacher, losses, grad);
        break;
    case Loss::JSD:
        divergence<Loss::JSD><<<d.rows, threads, 0, stream>>>(
            d.vocab, d.temperature, logits, teacher, losses, grad);
        break;
    }
    check(cudaGetLastError());
}

void forward(LoRA s, const float* x, const float* w, const float* adapters,
             float* y, float* hidden, cudaStream_t stream) {
    detail::validate(s);
    const float* b = adapters + std::size_t(s.rank) * s.inputs;
    multiply<false, true>(stream, x, adapters, hidden, s.rows, s.rank, s.inputs);
    multiply<false, true, true>(stream, x, w, y, s.rows, s.outputs, s.inputs,
                                1, false, hidden, b, s.rank, static_cast<float>(s.scale));
}

void backward(LoRA s, const float* x, const float* w, const float* adapters,
              const float* hidden, const float* dy, float* grad, float* dx,
              float* dh, bool accumulate, cudaStream_t stream) {
    detail::validate(s);
    const auto split = std::size_t(s.rank) * s.inputs;
    const float scale = static_cast<float>(s.scale);
    multiply<false, false>(stream, dy, adapters + split, dh, s.rows, s.rank, s.outputs, scale);
    multiply<true, false>(stream, dy, hidden, grad + split, s.outputs, s.rank,
                          s.rows, scale, accumulate);
    multiply<true, false>(stream, dh, x, grad, s.rank, s.inputs, s.rows, 1, accumulate);
    multiply<false, false, true>(stream, dy, w, dx, s.rows, s.inputs, s.outputs,
                                 1, false, dh, adapters, s.rank);
}

void adamw(const AdamW& opt, int step, std::size_t count, float* params,
           const float* grad, float* m, float* v, double* scratch,
           double gradient_scale, cudaStream_t stream) {
    if (!count) throw std::invalid_argument("empty AdamW parameters");
    const auto u = detail::prepare(opt, step, gradient_scale);
    const auto needed = (count - 1) / threads + 1;
    const auto blocks = needed > norm_workspace_size ? unsigned(norm_workspace_size) : unsigned(needed);
    partial_norm<<<blocks, threads, 0, stream>>>(grad, count, gradient_scale, scratch);
    check(cudaGetLastError());
    finish_norm<<<1, threads, 0, stream>>>(scratch, blocks);
    check(cudaGetLastError());
    const auto grid = needed > 65535 ? 65535u : unsigned(needed);
    update<<<grid, threads, 0, stream>>>(u, count, params, grad, m, v, scratch);
    check(cudaGetLastError());
}
} // namespace kld_lora::cuda
