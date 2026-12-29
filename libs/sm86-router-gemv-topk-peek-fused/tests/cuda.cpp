// SPDX-License-Identifier: MIT
#include "../support/cuda_fixture.hpp"

#include <chrono>
#include <string_view>

namespace {
namespace rf = router_fused;
using fixture::require;
using enum rf::ScoringMode;

void run(fixture::Gpu& gpu, const rf::Request& r, cudaGraphExec_t graph = nullptr) {
    rf::Mailbox reference{};
    require(rf::route_cpu(r, reference), "Invalid reference request");
    const auto expected = gpu.host->acquire() + 1u;
    for (auto& slot : gpu.host->routes) {
        slot = {UINT32_MAX, -1.0f};
    }
    if (graph) {
        CUDA_CHECK(cudaGraphLaunch(graph, gpu.stream));
    } else {
        CUDA_CHECK(rf::launch(gpu.device_request(r), gpu.mapped, gpu.state, gpu.stream));
    }
    // No CUDA synchronization, event, query or copy before reading the payload.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (gpu.host->acquire() != expected) {
        require(std::chrono::steady_clock::now() < deadline, "Mapped doorbell timed out");
    }
    fixture::compare(r, reference, *gpu.host);
    CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    require(gpu.host->acquire() == expected, "Expected exactly one doorbell per batch");
}

void graph_test(fixture::Gpu& gpu, const rf::Request& r) {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    const auto dev = gpu.device_request(r);
    CUDA_CHECK(cudaStreamBeginCapture(gpu.stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(rf::launch(dev, gpu.mapped, gpu.state, gpu.stream));
    CUDA_CHECK(cudaStreamEndCapture(gpu.stream, &graph));
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    require(count == 1, "Expected one graph node");
    cudaGraphNode_t node{};
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphGetNodes(graph, &node, &count));
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    require(type == cudaGraphNodeTypeKernel, "Expected a kernel graph node");
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    for (int i = 0; i < 16; ++i) {
        run(gpu, r, executable);
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
}
}  // namespace

int main(int argc, char** argv) {
    const std::string_view test = argc == 2 ? argv[1] : "";
    if (!fixture::available()) return 77;
    fixture::Data data;
    if (test != "ties") data.randomize();
    fixture::Gpu gpu(data);
    if (test == "parity") {
        for (auto mode : {Softmax, SigmoidBias}) {
            for (int m = 1; m <= 8; ++m) {
                for (int e : {64, 256, 384}) {
                    for (int k = 6; k <= 8; ++k) {
                        run(gpu, data.request(m, e, k, mode));
                    }
                }
            }
        }
        data.vary_input_scale();
        gpu.upload(data);
        run(gpu, data.request(8, 384, 8, Softmax));
        run(gpu, data.request(8, 384, 8, SigmoidBias));
    } else if (test == "ties") {
        run(gpu, data.request(8, 384, 8, Softmax));
        run(gpu, data.request(1, 64, 6, SigmoidBias));
        data.tied();
        gpu.upload(data);
        for (auto mode : {Softmax, SigmoidBias}) {
            run(gpu, data.request(4, 384, 8, mode));
            run(gpu, data.request(1, 64, 7, mode));
        }
        data.bias_tied();
        gpu.upload(data);
        run(gpu, data.request(3, 384, 8, SigmoidBias));
    } else if (test == "visibility") {
        for (int step = 0; step < 128; ++step) {
            auto r = data.request(step % 8 + 1, 384, step % 3 + 6, SigmoidBias);
            r.peek = data.request(1, 384, 6, Softmax).peek;
            run(gpu, r);
        }
    } else if (test == "graph") {
        graph_test(gpu, data.request(8, 384, 7, SigmoidBias));
    } else {
        return 2;
    }
    return 0;
}
