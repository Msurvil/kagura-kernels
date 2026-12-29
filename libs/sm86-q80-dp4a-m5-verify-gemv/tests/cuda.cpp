#include "../support/cuda.hpp"

#include <algorithm>
#include <string_view>
#include <vector>

namespace {

using q80::Block;
using q80::LoadPolicy;
using q80::Shape;
using sample::require;

void arguments() {
    constexpr Shape good{5, 1, 32};
    constexpr auto policy = LoadPolicy::streaming;
    constexpr auto bad = static_cast<LoadPolicy>(7);
    Block dummy{};
    float result{};
    cudaFuncAttributes info{};
    const auto invalid = [](cudaError_t status) {
        require(status == cudaErrorInvalidValue, "Missing argument rejection");
    };
    invalid(q80::launch({9, 1, 32}, &dummy, &dummy, &result, policy, nullptr));
    invalid(q80::launch({1, 1, 33}, &dummy, &dummy, &result, policy, nullptr));
    invalid(q80::launch(good, nullptr, &dummy, &result, policy, nullptr));
    invalid(q80::launch(good, &dummy, nullptr, &result, policy, nullptr));
    invalid(q80::launch(good, &dummy, &dummy, nullptr, policy, nullptr));
    invalid(q80::launch(good, &dummy, &dummy, &result, bad, nullptr));
    invalid(q80::attributes(0, policy, &info));
    invalid(q80::attributes(5, bad, &info));
    invalid(q80::attributes(1, policy, nullptr));
}

void parity(Shape s, int offset, cudaStream_t stream) {
    const int blocks = s.k / 32;
    std::vector<Block> w(s.n * blocks + offset), x(s.m * blocks);
    sample::fill(w, 123);
    sample::fill(x, 456);
    auto weights = std::span(w).subspan(offset);
    // Exercise binary16 endpoints, a negative scale, and the maximum int32 dot.
    weights[0].d = 1;
    x[0].d = 0x8001;
    for (auto& value : weights[0].qs) value = -128;
    for (auto& value : x[0].qs) value = -128;
    if (blocks >= 4) {
        weights[1].d = 0x8000;
        weights[2].d = 0x7bff;
        weights[3].d = 0x8001;
    }

    std::vector<float> expected(s.m * s.n + 2, -123.5f), actual(expected.size());
    sample::Buffer<Block> dw(w.size()), dx(x.size());
    sample::Buffer<float> dy(expected.size());
    dw.upload(w, stream);
    dx.upload(x, stream);
    require(q80::reference(s, weights, x, std::span(expected).subspan(1)), "Invalid CPU shape");
    for (const auto policy : sample::policies) {
        std::fill(actual.begin(), actual.end(), -123.5f);
        dy.upload(actual, stream);
        CUDA_CHECK(q80::launch(s, dw.data + offset, dx.data, dy.data + 1, policy, stream));
        dy.download(actual, stream);
        sample::compare(actual, expected, s, policy);
    }
}

void graph(Shape s, LoadPolicy policy, cudaStream_t stream) {
    const int blocks = s.k / 32;
    std::vector<Block> w(s.n * blocks), x(s.m * blocks);
    std::vector<float> expected(s.m * s.n), actual(expected.size());
    sample::Buffer<Block> dw(w.size()), dx(x.size());
    sample::Buffer<float> dy(expected.size());
    sample::fill(w, 23);
    sample::fill(x, 45);
    dw.upload(w, stream);
    dx.upload(x, stream);
    CUDA_CHECK(q80::launch(s, dw.data, dx.data, dy.data, policy, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t captured{};
    cudaGraphExec_t exec{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_CHECK(q80::launch(s, dw.data, dx.data, dy.data, policy, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(captured, nullptr, &count));
    require(count == 1, "Expected a single captured kernel");
    cudaGraphNode_t node{};
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphGetNodes(captured, &node, &count));
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    require(type == cudaGraphNodeTypeKernel, "Unexpected non-kernel graph node");
    CUDA_CHECK(cudaGraphInstantiate(&exec, captured, 0));
    for (unsigned seed : {111u, 333u}) {
        sample::fill(x, seed);
        dx.upload(x, stream);
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        dy.download(actual, stream);
        require(q80::reference(s, w, x, expected), "Invalid CPU shape");
        sample::compare(actual, expected, s, policy);
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(captured));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    if (name == "arguments") {
        arguments();
        return 0;
    }
    if (!sample::select_gpu()) return 77;
    sample::check_resources();
    if (name == "resources") return 0;

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (name == "parity") {
        for (int m = 1; m <= 8; ++m) {
            for (int blocks : {1, 2, 3, 4, 5, 28, 31, 32, 33, 36, 160, 163}) {
                parity({m, blocks == 1 ? 1 : 7, blocks * 32}, 0, stream);
            }
            parity({m, 3, 5120}, 1, stream);
            parity({m, 5120, 5120}, 0, stream);
        }
    } else if (name == "graph") {
        for (int m = 1; m <= 8; ++m) {
            for (const auto policy : sample::policies) graph({m, 13, 5120}, policy, stream);
        }
    } else {
        return 2;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
