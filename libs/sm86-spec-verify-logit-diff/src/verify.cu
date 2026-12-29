// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <math_constants.h>
#include <initializer_list>
#include <spec_verify/cuda.hpp>
#include <spec_verify/philox.hpp>
#include "detail.hpp"

namespace spec_verify {
namespace {

constexpr unsigned full = 0xffffffffu;
constexpr int width = 32;

__device__ __forceinline__ double warp_sum(double x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(full, x, d);
    return __shfl_sync(full, x, 0);
}

// A warp owns a full distribution, including the possibly short last tile.
template<bool Logits>
__device__ __forceinline__ float maximum(const float* row, unsigned n, unsigned lane,
                                          int& index) {
    float high = -CUDART_INF_F;
    index = -1;
    bool bad = false;
    for (unsigned j = lane; j < n; j += width) {
        const float x = row[j];
        bad |= !(x < CUDART_INF_F) || (!Logits && x < 0);
        if (x > high) {
            index = static_cast<int>(j);
            high = x;
        }
    }
    for (int d = 16; d; d >>= 1) {
        const float other = __shfl_down_sync(full, high, d);
        const int candidate = __shfl_down_sync(full, index, d);
        if (other > high || (other == high && candidate < index)) {
            high = other;
            index = candidate;
        }
    }
    high = __shfl_sync(full, high, 0);
    if (__any_sync(full, bad) || (!Logits && high == 0)) {
        index = -1;
        return -CUDART_INF_F;
    }
    return high;
}

template<int M, bool Logits>
__global__ void greedy_kernel(Batch b) {
    constexpr int capacity = M ? M : 8;
    __shared__ int picks[capacity + 1];
    const int steps = M ? M : b.steps;
    const std::size_t item = blockIdx.x;
    const int step = threadIdx.x / width;
    const auto* row = b.target + (item * (steps + 1) + step) * b.vocab_size;
    int best;
    maximum<Logits>(row, b.vocab_size, threadIdx.x % width, best);
    if (threadIdx.x % width == 0) picks[step] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        int count = 0;
        for (; count < steps; ++count) {
            if (picks[count] < 0) break;
            const int x = b.proposals[item * steps + count];
            if (x < 0 || x >= b.vocab_size) {
                b.results[item] = {-1, -1, 0};
                return;
            }
            if (x != picks[count]) break;
        }
        b.results[item] = detail::finish<M>(b, item, count, picks[count]);
    }
}

struct Row {
    const float* data;
    double high;
    double total;

    template<bool Logits>
    __device__ __forceinline__ double weight(unsigned j) const {
        if constexpr (Logits) return exp(static_cast<double>(data[j]) - high);
        return data[j];
    }

    template<bool Logits>
    __device__ __forceinline__ bool normalize(unsigned n, unsigned lane) {
        high = 0;
        if constexpr (Logits) {
            int ignored;
            high = maximum<true>(data, n, lane, ignored);
            if (high == -CUDART_INF) return false;
        }
        double sum = 0;
        bool bad = false;
        for (unsigned j = lane; j < n; j += width) {
            const double w = weight<Logits>(j);
            if constexpr (!Logits) bad |= !(w >= 0 && w < CUDART_INF);
            sum += w;
        }
        total = warp_sum(sum);
        return !__any_sync(full, bad) && total > 0;
    }
};

struct Step {
    Row p, q;
    int decision; // -1 invalid, 0 sample here, 1 accept

    template<bool Logits>
    __device__ __forceinline__ double mass(unsigned j) const {
        const double a = p.weight<Logits>(j);
        if (!q.data) return a;
        const double diff = a * q.total - q.weight<Logits>(j) * p.total;
        return diff > 0 ? diff : 0.0;
    }
};

template<bool Logits>
__device__ __forceinline__ Step evaluate(const Batch& b, std::size_t item, int steps,
                                          int i, unsigned lane) {
    const unsigned n = b.vocab_size;
    Step s{};
    s.decision = -1;
    s.p.data = b.target + (item * (steps + 1) + i) * n;
    if (!s.p.normalize<Logits>(n, lane)) return s;
    if (i == steps) {
        s.decision = 0;
        return s;
    }
    const int x = b.proposals[item * steps + i];
    if (x < 0 || static_cast<unsigned>(x) >= n) return s;
    s.q.data = b.draft + (item * steps + i) * n;
    if (!s.q.normalize<Logits>(n, lane)) return s;
    const double q = s.q.weight<Logits>(x);
    if (!(q > 0)) return s;
    const double px = s.p.weight<Logits>(x) * s.q.total;
    const double qx = q * s.p.total;
    const double u = uniform(b.seed, detail::sequence(b, item), i, Draw::accept);
    s.decision = px >= qx || u * qx < px;
    return s;
}

// Only the selected warp walks its segment a second time, in token order.
// A final last-positive fallback handles rounding at the upper endpoint.
template<bool Logits>
__device__ __forceinline__ int select_in_segment(const Step& s, unsigned begin,
                                                 unsigned end, unsigned lane, double threshold) {
    int last = -1;
    for (unsigned tile = begin; tile < end; tile += width) {
        const unsigned j = tile + lane;
        const double w = j < end ? s.mass<Logits>(j) : 0.0;
        const unsigned active = __ballot_sync(full, w > 0);
        if (!active) continue;
        last = static_cast<int>(tile + 31 - __clz(active));
        const double tile_mass = warp_sum(w);
        if (threshold < tile_mass) {
            double cdf = w;
            for (int d = 1; d < width; d <<= 1) {
                const double prev = __shfl_up_sync(full, cdf, d);
                if (lane >= static_cast<unsigned>(d)) cdf += prev;
            }
            const unsigned hits = __ballot_sync(full, w > 0 && threshold < cdf);
            return hits ? static_cast<int>(tile + __ffs(hits) - 1) : last;
        }
        threshold -= tile_mass;
    }
    return last;
}

template<int M, bool Logits>
__global__ void sample_kernel(Batch b) {
    constexpr int capacity = M ? M : 8;
    __shared__ Step rows[capacity + 1];
    __shared__ double masses[capacity + 1];
    __shared__ int count;
    __shared__ double draw;
    const int steps = M ? M : b.steps;
    const std::size_t item = blockIdx.x;
    const int warp = threadIdx.x / width;
    const unsigned lane = threadIdx.x % width;
    const Step local = evaluate<Logits>(b, item, steps, warp, lane);
    if (lane == 0) rows[warp] = local;
    __syncthreads();

    if (threadIdx.x == 0) {
        int i = 0;
        while (i < steps && rows[i].decision == 1) ++i;
        count = rows[i].decision < 0 ? -1 : i;
        draw = uniform(b.seed, detail::sequence(b, item), i, Draw::bonus);
        if (count < 0) b.results[item] = {-1, -1, 0};
    }
    __syncthreads();
    if (count < 0) return;

    // Redistribute the chosen row over all warps. Contiguous segments preserve
    // the reference CDF order, even for vocabularies smaller than one warp.
    const Step selected = rows[count];
    const unsigned n = b.vocab_size;
    const unsigned tiles = (n + width - 1) / width;
    const unsigned span = ((tiles + steps) / (steps + 1)) * width;
    const unsigned begin = warp * span;
    const unsigned end = min(begin + span, n);
    double partial = 0;
    for (unsigned j = begin + lane; j < end; j += width)
        partial += selected.mass<Logits>(j);
    const double segment = warp_sum(partial);
    if (lane == 0) masses[warp] = segment;
    __syncthreads();

    double total = 0;
    for (int i = 0; i <= steps; ++i) total += masses[i];
    double threshold = draw * total;
    double within = 0;
    int chosen = -1;
    for (int i = 0; i <= steps; ++i) {
        if (masses[i] > 0) {
            chosen = i;
            within = threshold;
            if (threshold < masses[i]) break;
            threshold -= masses[i];
        }
    }
    if (chosen < 0) {
        if (threadIdx.x == 0) b.results[item] = {-1, -1, 0};
        return;
    }
    if (warp != chosen) return;
    const int token = select_in_segment<Logits>(selected, begin, end, lane, within);
    if (lane == 0) b.results[item] = detail::finish<M>(b, item, count, token);
}

template<int M, bool Logits>
cudaError_t enqueue(const Batch& b, cudaStream_t stream) {
    const unsigned threads = ((M ? M : b.steps) + 1) * width;
    if (b.mode == Mode::greedy)
        greedy_kernel<M, Logits><<<b.batch_size, threads, 0, stream>>>(b);
    else
        sample_kernel<M, Logits><<<b.batch_size, threads, 0, stream>>>(b);
    return cudaGetLastError();
}

template<class Kernel>
cudaError_t check(Kernel kernel) {
    cudaFuncAttributes attr{};
    const auto err = cudaFuncGetAttributes(&attr, kernel);
    if (err != cudaSuccess) return err;
    return attr.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

template<int M, bool Logits>
cudaError_t check_pair() {
    const auto err = check(greedy_kernel<M, Logits>);
    return err == cudaSuccess ? check(sample_kernel<M, Logits>) : err;
}

} // namespace

cudaError_t launch(const Batch& b, cudaStream_t stream) noexcept {
    if (!valid(b)) return cudaErrorInvalidValue;
    if (b.steps == 5) {
        return b.format == Format::logits ? enqueue<5, true>(b, stream)
                                          : enqueue<5, false>(b, stream);
    }
    return b.format == Format::logits ? enqueue<0, true>(b, stream)
                                      : enqueue<0, false>(b, stream);
}

cudaError_t check_kernels() noexcept {
    for (auto pair : {check_pair<0, false>, check_pair<0, true>,
                      check_pair<5, false>, check_pair<5, true>}) {
        const auto err = pair();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

} // namespace spec_verify
