#include "wddm/cuda.hpp"
#include "wddm/workload.hpp"

#include <iostream>

using namespace wddm;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void check_capture() {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    void* value{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    check(cudaMalloc(&value, sizeof(float)) == cudaSuccess, "allocation");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin");
    enqueue_layer(static_cast<float*>(value), 1, layer_bias(0), stream);
    check(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end");
    std::size_t nodes{};
    check(cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 1, "graph nodes");
    check(cudaGraphDestroy(graph) == cudaSuccess, "destroy");
    check(cudaStreamDestroy(stream) == cudaSuccess, "destroy stream");
    check(cudaFree(value) == cudaSuccess, "free");
}

int main() try {
    if (!cuda_device_available()) {
        std::cout << "Skipped, no compatible CUDA device or driver\n";
        return 77;
    }
    check_cuda_kernels();
    check_capture();
    for (auto plan : plans) {
        for (auto n : {1u, 257u, 4096u}) {
            CudaRunner runner(plan, n);
            for (bool instrument : {false, true, false, true}) {
                const auto m = runner.sample(instrument);
                check(runner.matches_reference(), "CPU/CUDA bitwise mismatch");
                check(m.polls > 0 && m.wall_ns >= m.submit_ns + m.polling_ns, "host timing");
                check(m.gpu.idle_ns >= m.gpu.max_gap_ns, "device gaps");
                if (!instrument) check(m.gpu == GpuTimes{}, "plain timestamps");
                else check(m.gpu.busy_ns + m.gpu.idle_ns > 0, "empty timestamp envelope");
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
