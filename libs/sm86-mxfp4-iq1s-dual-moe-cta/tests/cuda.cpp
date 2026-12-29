#include "device.hpp"

namespace {

using namespace dual_moe;
using gpu::check;

void capture_and_replay(cudaStream_t stream) {
    fixture::Data host({2, 5, 4, 2, Projection::up, Packing::adjacent, true});
    host.slots = {3, 1, -1, 0, 2};
    gpu::DeviceData device(host, stream);

    cudaGraph_t graph{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(gemv_cuda(device.batch, stream));
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    if (count != 1) {
        throw std::runtime_error("expected exactly one graph node");
    }
    cudaGraphNode_t node{};
    check(cudaGraphGetNodes(graph, &node, &count));
    cudaGraphNodeType type{};
    check(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) {
        throw std::runtime_error("expected a kernel graph node");
    }
    cudaGraphExec_t exec{};
    check(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            // Change both formats and mask a different route with the same graph.
            host.slots = {0, 2, 2, 4, 1};
            device.slots.upload(host.slots, stream);
        }
        check(cudaMemsetAsync(device.batch.output, 0xff, host.output.size() * sizeof(float), stream));
        check(cudaGraphLaunch(exec, stream));
        device.verify(host, stream);
    }
    check(cudaGraphExecDestroy(exec));
}

void direct(Shape shape, cudaStream_t stream) {
    fixture::Data host(shape);
    gpu::DeviceData device(host, stream);
    check(gemv_cuda(device.batch, stream));
    device.verify(host, stream);
}

} // namespace

int main() try {
    if (!gpu::available()) {
        return 77;
    }
    gpu::Stream stream;
    if (gemv_cuda({}, stream.handle) != cudaErrorInvalidValue) {
        throw std::runtime_error("invalid batch accepted");
    }
    capture_and_replay(stream.handle);
    for (int m = 1; m <= max_m; ++m) {
        direct({m, 2, 2, 1, m % 2 ? Projection::up : Projection::down,
                m % 3 ? Packing::adjacent : Packing::split_halves}, stream.handle);
    }
    direct({1, 1, 1, 0}, stream.handle);
    direct({1, 1, 1, 1}, stream.handle);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "CUDA parity failed: %s\n", e.what());
    return 1;
}
