#pragma once

#include "data.hpp"

#include <mhc/cuda.hpp>

#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace sample {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(cudaGetErrorName(status)) + " - " +
                                 cudaGetErrorString(status));
    }
}

inline bool available() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        std::printf("Skipping CUDA test (%s)\n", cudaGetErrorString(status));
        return false;
    }
    check(status);
    int device = -1;
    cudaDeviceProp props{};
    for (int i = 0; i < count; ++i) {
        check(cudaGetDeviceProperties(&props, i));
        const int arch = 10 * props.major + props.minor;
        if (arch >= 86) device = i;
        if (arch == 86) break;
    }
    if (device == -1) {
        std::puts("Skipping CUDA test (no sm_86 or newer GPU)");
        return false;
    }
    check(cudaSetDevice(device));
    check(cudaGetDeviceProperties(&props, device));
    std::printf("%s, sm_%d%d\n", props.name, props.major, props.minor);
    check(check_local_memory());
    std::puts("cudaFuncGetAttributes verified localSizeBytes == 0 on all kernels");
    return true;
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

class DeviceData {
    struct Free {
        void operator()(void* ptr) const noexcept { cudaFree(ptr); }
    };
    std::vector<std::unique_ptr<void, Free>> allocations;

    template<class T>
    std::span<T> copy(const std::vector<T>& src) {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, src.size() * sizeof(T)));
        std::unique_ptr<void, Free> owner(ptr);
        allocations.push_back(std::move(owner));
        check(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return {static_cast<T*>(ptr), src.size()};
    }

public:
    Views views;

    explicit DeviceData(const Data& data)
        : views{data.m, copy(data.residual), copy(data.routed), copy(data.shared),
                copy(data.post), copy(data.mix), copy(data.even), copy(data.odd),
                {copy(data.sum), copy(data.expanded)}} {
        check(cudaStreamSynchronize(nullptr));
    }
};

inline void verify(cudaStream_t stream, std::span<const bf16> device,
                   std::span<const bf16> expected) {
    check(cudaStreamSynchronize(stream));
    std::vector<bf16> host(device.size());
    check(cudaMemcpy(host.data(), device.data(), device.size_bytes(), cudaMemcpyDeviceToHost));
    compare(host, expected);
}

class Graph {
    cudaGraphExec_t exec{};
public:
    Graph(cudaStream_t stream, Views data, int depth, bool fuse) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        cudaError_t status = cudaSuccess;
        for (int i = 0; i < depth && status == cudaSuccess; ++i) {
            const auto op = data.layer(i);
            status = fuse ? launch_fused(op, stream) : launch_split(op, data.scratch, stream);
        }
        cudaGraph_t graph{};
        const auto end = cudaStreamEndCapture(stream, &graph);
        using GraphObject = std::remove_pointer_t<cudaGraph_t>;
        std::unique_ptr<GraphObject, decltype(&cudaGraphDestroy)> owner(graph, cudaGraphDestroy);
        check(status);
        check(end);
        std::size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        if (count != static_cast<std::size_t>(depth) * (fuse ? 1 : 3)) {
            throw std::runtime_error("unexpected graph node count");
        }
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (auto node : nodes) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel) {
                throw std::runtime_error("non-kernel node captured");
            }
        }
        check(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    }

    void launch(cudaStream_t stream) const { check(cudaGraphLaunch(exec, stream)); }
    ~Graph() { cudaGraphExecDestroy(exec); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
};

} // namespace sample
