#include "wddm/cuda.hpp"
#include "wddm/workload.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace wddm {
namespace {

constexpr unsigned threads = 256;

__device__ __forceinline__ Nanoseconds device_time() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

template<bool instrument>
__global__ void layer_kernel(float* data, std::size_t n, float bias, BlockTimes* stamps) {
    if constexpr (instrument) {
        if (threadIdx.x == 0) stamps[blockIdx.x].begin = device_time();
        __syncthreads();
    }
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) data[i] = bias - data[i];
    if constexpr (instrument) {
        __syncthreads();
        if (threadIdx.x == 0) stamps[blockIdx.x].end = device_time();
    }
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed with " + cudaGetErrorString(status));
}

unsigned grid_size(std::size_t n) {
    if (!n || (n - 1) / threads >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("unsupported element count");
    return static_cast<unsigned>(1 + (n - 1) / threads);
}

void launch(float* data, std::size_t n, float bias, BlockTimes* stamps, cudaStream_t stream) {
    const auto blocks = grid_size(n);
    if (stamps)
        layer_kernel<true><<<blocks, threads, 0, stream>>>(data, n, bias, stamps);
    else
        layer_kernel<false><<<blocks, threads, 0, stream>>>(data, n, bias, nullptr);
    check(cudaGetLastError(), "layer launch");
}

using Clock = std::chrono::steady_clock;
Nanoseconds elapsed(Clock::time_point start, Clock::time_point stop) {
    return static_cast<Nanoseconds>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
}

} // namespace

bool cuda_device_available() {
    int count{};
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice) return false;
    check(status, "enumerate devices");
    if (count == 0) return false;
    int current{};
    cudaDeviceProp properties{};
    check(cudaGetDevice(&current), "get current device");
    check(cudaGetDeviceProperties(&properties, current), "get device properties");
    return properties.major > 8 || (properties.major == 8 && properties.minor >= 6);
}

void check_cuda_kernels() {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, layer_kernel<false>), "plain kernel attributes");
    if (attributes.localSizeBytes != 0) throw std::runtime_error("plain kernel uses local memory");
    check(cudaFuncGetAttributes(&attributes, layer_kernel<true>), "timed kernel attributes");
    if (attributes.localSizeBytes != 0) throw std::runtime_error("timed kernel uses local memory");
}

void enqueue_layer(float* data, std::size_t elements, float bias, cudaStream_t stream) {
    if (!data) throw std::invalid_argument("null device buffer");
    launch(data, elements, bias, nullptr, stream);
}

struct CudaRunner::Impl {
    Plan plan{};
    std::size_t elements = 0;
    unsigned blocks = 0;
    cudaStream_t stream{};
    cudaEvent_t done{};
    bool complete = false;
    float* device{};
    BlockTimes* stamps{};
    std::vector<float> input, expected, output;
    std::vector<BlockTimes> times;
    using Graphs = std::array<cudaGraphExec_t, layer_count>;
    std::array<Graphs, 2> graphs{};

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        for (const auto& set : graphs)
            for (auto graph : set)
                if (graph) cudaGraphExecDestroy(graph);
        if (done) cudaEventDestroy(done);
        if (device) cudaFree(device);
        if (stamps) cudaFree(stamps);
        if (stream) cudaStreamDestroy(stream);
    }

    void enqueue(std::size_t first, std::size_t count, bool instrument) {
        for (auto i = first; i < first + count; ++i) {
            auto* destination = instrument ? stamps + i * blocks : nullptr;
            launch(device, elements, layer_bias(i), destination, stream);
        }
    }

    void capture(std::size_t first, std::size_t count, bool instrument) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        try {
            enqueue(first, count, instrument);
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        auto& executable = graphs[instrument][first];
        const auto status = cudaGraphInstantiate(&executable, graph, 0);
        cudaGraphDestroy(graph);
        check(status, "instantiate graph");
        check(cudaGraphUpload(executable, stream), "upload graph");
    }

    void init(Plan requested, std::size_t n) {
        if (!requested.valid()) throw std::invalid_argument("invalid kick plan");
        plan = requested;
        elements = n;
        blocks = grid_size(n);
        check_cuda_kernels();
        input.resize(n);
        output.resize(n);
        for (std::size_t i = 0; i < n; ++i) input[i] = input_value(i);
        expected = input;
        reference(expected);
        times.resize(layer_count * blocks);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create completion event");
        check(cudaMalloc(&device, n * sizeof(float)), "allocate data");
        check(cudaMalloc(&stamps, times.size() * sizeof(BlockTimes)), "allocate timestamps");
        if (plan.mode == Mode::graph) {
            for (std::size_t i = 0; i < layer_count; i += plan.interval) {
                const auto count = plan.batch_size(layer_count - i);
                capture(i, count, false);
                capture(i, count, true);
            }
            check(cudaStreamSynchronize(stream), "finish graph uploads");
        }
    }

    GpuTimes read_times() {
        check(cudaMemcpy(times.data(), stamps, times.size() * sizeof(BlockTimes),
                         cudaMemcpyDeviceToHost), "read timestamps");
        return summarize_blocks(times, blocks);
    }

    Measurement sample(bool instrument) {
        complete = false;
        check(cudaMemcpyAsync(device, input.data(), elements * sizeof(float),
                              cudaMemcpyHostToDevice, stream), "reset input");
        check(cudaStreamSynchronize(stream), "finish input reset");
        Measurement result;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < layer_count; i += plan.interval) {
            if (plan.mode == Mode::graph) {
                check(cudaGraphLaunch(graphs[instrument][i], stream), "launch graph");
            } else {
                enqueue(i, plan.batch_size(layer_count - i), instrument);
                const auto status = cudaStreamQuery(stream);
                if (status != cudaErrorNotReady) check(status, "query stream");
            }
        }
        const auto submitted = Clock::now();
        check(cudaEventRecord(done, stream), "record completion");
        const auto recorded = Clock::now();
        for (;;) {
            ++result.polls;
            const auto status = cudaEventQuery(done);
            if (status == cudaErrorNotReady) continue;
            check(status, "poll completion");
            break;
        }
        const auto stop = Clock::now();
        result.submit_ns = elapsed(start, submitted);
        result.wall_ns = elapsed(start, stop);
        result.polling_ns = elapsed(recorded, stop);
        if (instrument) result.gpu = read_times();
        complete = true;
        return result;
    }
};

CudaRunner::CudaRunner(Plan plan, std::size_t elements) : impl_(std::make_unique<Impl>()) {
    impl_->init(plan, elements);
}

CudaRunner::~CudaRunner() = default;

Measurement CudaRunner::sample(bool instrument) {
    return impl_->sample(instrument);
}

bool CudaRunner::matches_reference() {
    if (!impl_->complete) throw std::logic_error("no completed CUDA sample");
    const auto bytes = impl_->elements * sizeof(float);
    check(cudaMemcpy(impl_->output.data(), impl_->device, bytes, cudaMemcpyDeviceToHost),
          "read output");
    return std::memcmp(impl_->output.data(), impl_->expected.data(), bytes) == 0;
}

} // namespace wddm
