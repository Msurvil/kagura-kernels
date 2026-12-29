#include "device.hpp"
#include "edges.hpp"

#include <array>
#include <string_view>

namespace {
using namespace sample;

// Rejections happen before any runtime call, so this also runs on toolkit-only hosts.
void validation() {
    Fixture data;
    auto p = data.problem(1);
    p.tokens = 0;
    require(gpu::fused(p, nullptr) == cudaErrorInvalidValue, "invalid CUDA token count");
    p = data.problem(1);
    require(gpu::two_pass(p, {}, nullptr) == cudaErrorInvalidValue, "missing workspace");
    auto misaligned = [](auto span) {
        return reinterpret_cast<std::uintptr_t>(span.data()) % 16 ? 0 : 1;
    };
    p.input = std::span{data.x}.subspan(misaligned(p.input), hidden);
    require(gpu::fused(p, nullptr) == cudaErrorInvalidValue, "unaligned float4");
    data.gate.values.resize(elements + 1);
    p = data.problem(1);
    auto bytes = std::span{data.gate.values};
    p.weights.gate.values = bytes.subspan(misaligned(bytes), elements);
    require(gpu::fused(p, nullptr) == cudaErrorInvalidValue, "unaligned uint4");
}

void parity() {
    Fixture data;
    data.randomize();
    const auto expected = oracle(data);
    Device device;
    device.upload(data);
    for (int m = 1; m <= max_tokens; ++m) {
        const auto p = device.problem(m);
        for (bool fuse : {true, false}) {
            cuda_check(cudaMemsetAsync(p.output.data(), 0xff, p.output.size_bytes(), device.stream));
            device.run(p, fuse);
            compare(device.download(data, p), expected, fuse ? "CUDA fused" : "CUDA two-pass");
        }
    }
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

void graph() {
    Fixture data;
    data.randomize(10101);
    const auto expected = oracle(data);
    Device device;
    device.upload(data);
    const auto p = device.problem(max_tokens);
    for (bool fuse : {true, false}) {
        Graph captured;
        device.x.upload(data.x, device.stream);
        device.run(p, fuse);
        cuda_check(cudaStreamSynchronize(device.stream));
        cuda_check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
        device.run(p, fuse);
        cuda_check(cudaStreamEndCapture(device.stream, &captured.graph));
        std::size_t count = 0;
        cuda_check(cudaGraphGetNodes(captured.graph, nullptr, &count));
        require(count == 2, "expected exactly two graph nodes");
        std::array<cudaGraphNode_t, 2> nodes{};
        cuda_check(cudaGraphGetNodes(captured.graph, nodes.data(), &count));
        int kernels = 0, clears = 0;
        for (auto node : nodes) {
            cudaGraphNodeType type{};
            cuda_check(cudaGraphNodeGetType(node, &type));
            kernels += type == cudaGraphNodeTypeKernel;
            clears += type == cudaGraphNodeTypeMemset;
        }
        require(kernels == (fuse ? 1 : 2) && clears == (fuse ? 1 : 0), "unexpected graph nodes");
        cuda_check(cudaGraphInstantiateWithFlags(&captured.exec, captured.graph, 0));
        cuda_check(cudaGraphLaunch(captured.exec, device.stream));
        compare(device.download(data, p), expected, fuse ? "graph fused" : "graph two-pass");
        cuda_check(cudaMemsetAsync(device.x.view().data(), 0, p.input.size_bytes(), device.stream));
        cuda_check(cudaGraphLaunch(captured.exec, device.stream));
        auto y = device.download(data, p);
        require(std::all_of(y.begin(), y.end(), [](float v){ return v == 0; }), "stale replay");
    }
}

void edges() {
    Fixture data;
    const auto expected = sparse(data);
    Device device;
    device.upload(data);
    const auto p = device.problem(max_tokens);
    for (bool fuse : {true, false}) {
        device.run(p, fuse);
        check_sparse(device.download(data, p), expected);
    }
    data.down.exponents.back() = 255;
    data.down.values[0] = 127;
    device.upload(data);
    for (bool fuse : {true, false}) {
        device.run(p, fuse);
        const auto y = device.download(data, p);
        require(std::isnan(y.front()) && std::isnan(y.back()), "CUDA NaN propagation");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "validation") {
            validation();
            return 0;
        }
        if (!sample::select_device()) return 77;
        if (name == "local_memory") std::puts("All kernels have localSizeBytes == 0");
        else if (name == "parity") parity();
        else if (name == "graph") graph();
        else if (name == "edges") edges();
        else return 2;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
