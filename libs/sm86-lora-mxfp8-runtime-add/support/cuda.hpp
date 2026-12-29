#pragma once

#include "data.hpp"
#include "sm86_lora/cuda.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace gpu {

using namespace sm86_lora;

inline void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %d: %s\n", static_cast<int>(status),
                     cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

inline bool select_device() {
    int count = 0;
    const auto result = cudaGetDeviceCount(&count);
    if (result == cudaErrorInsufficientDriver || result == cudaErrorNoDevice) {
        std::printf("Skipping CUDA execution: %s\n", cudaGetErrorString(result));
        return false;
    }
    check(result);
    int selected = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, i));
        const int arch = 10 * props.major + props.minor;
        if (arch >= 86 && selected < 0) selected = i;
        if (arch == 86) {
            selected = i;
            break;
        }
    }
    if (selected < 0) {
        std::puts("Skipping CUDA execution: no sm_86 or newer device");
        return false;
    }
    check(cudaSetDevice(selected));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, selected));
    std::printf("%s (sm_%d%d)\n", props.name, props.major, props.minor);
    return true;
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) : count_(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& source) : Buffer(source.size()) {
        check(cudaMemcpy(ptr_, source.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data() const { return ptr_; }

    std::vector<T> read() const {
        std::vector<T> result(count_);
        check(cudaMemcpy(result.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }

private:
    std::size_t count_;
    T* ptr_{};
};

struct Problem {
    Buffer<std::uint8_t> weights, scales;
    Buffer<float> x, a, b, y, workspace;
    Buffer<Adapter> state{1};

    explicit Problem(const sample::Problem& host)
        : weights(host.weights), scales(host.scales), x(host.x), a(host.a), b(host.b),
          y(host.y.size()), workspace(workspace_elements(max_batch)) {
        // Complete pageable host copies before using the nonblocking stream.
        check(cudaDeviceSynchronize());
    }

    Layer layer(int m) const {
        return {m, x.data(), weights.data(), scales.data(), y.data()};
    }
    Adapter adapter(int rank, float scale = 0.5f) const {
        return {a.data(), b.data(), rank, scale};
    }
};

class Graph {
public:
    template<class Launch>
    Graph(cudaStream_t stream, std::size_t expected_nodes, Launch launch) {
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        check(cudaStreamEndCapture(stream, &graph));
        std::size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        require(count == expected_nodes, "Unexpected graph node count");
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(graph, nodes.data(), &count));
        for (auto node : nodes) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(node, &type));
            require(type == cudaGraphNodeTypeKernel, "Expected only kernel nodes in capture");
        }
        check(cudaGraphInstantiate(&exec_, graph, 0));
        check(cudaGraphDestroy(graph));
    }
    ~Graph() { cudaGraphExecDestroy(exec_); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    void replay(cudaStream_t stream) const { check(cudaGraphLaunch(exec_, stream)); }

private:
    cudaGraphExec_t exec_{};
};

} // namespace gpu
