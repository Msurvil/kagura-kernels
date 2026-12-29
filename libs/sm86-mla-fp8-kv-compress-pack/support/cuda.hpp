#pragma once

#include <mla/cuda.hpp>

#include <cstdio>
#include <cstdlib>

namespace gpu {

inline void check(cudaError_t result, const char* operation, int line) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "Line %d, %s failed with %s\n", line, operation,
                     cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) ::gpu::check((call), #call, __LINE__)

inline bool select_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice) {
        std::printf("Skipped, %s\n", cudaGetErrorString(status));
        return false;
    }
    CUDA_CHECK(status);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, i));
        if (props.major * 10 + props.minor < 86) continue;
        CUDA_CHECK(cudaSetDevice(i));
        std::printf("%s (sm_%d%d)\n", props.name, props.major, props.minor);
        return true;
    }
    std::puts("Skipped, need a device with compute capability >= 8.6");
    return false;
}

struct Buffers {
    cudaStream_t stream{};
    mla::Row* rows{};
    mla::Slot* ring{};
    std::uint32_t* next{};

    explicit Buffers(unsigned capacity) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&rows), mla::max_rows * sizeof(*rows)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ring), capacity * sizeof(*ring)));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&next), sizeof(*next)));
    }
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        CUDA_CHECK(cudaFree(next));
        CUDA_CHECK(cudaFree(ring));
        CUDA_CHECK(cudaFree(rows));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};

    template<class Record>
    Graph(cudaStream_t stream, Record record) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        record();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
};

} // namespace gpu
