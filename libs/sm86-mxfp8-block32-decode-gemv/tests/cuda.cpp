#include "check.hpp"
#include "../support/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string_view>

namespace {
using namespace support;
constexpr std::array all_m{1, 2, 4, 5, 8};

void compare(const Problem& p, const std::vector<float>& actual) {
    CHECK(p.y.size() == actual.size());
    double xy = 0, xx = 0, yy = 0, max_abs_err = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double b = p.y[i];
        CHECK(std::isfinite(a) && std::isfinite(b));
        max_abs_err = std::max(max_abs_err, std::abs(a - b));
        xy += a * b;
        xx += a * a;
        yy += b * b;
    }
    const double cosine = xy / std::sqrt(xx * yy);
    std::cout << "M=" << p.shape.m << " N=" << p.shape.n << " K=" << p.shape.k
              << " cosine=" << cosine << " max_abs_err=" << max_abs_err << '\n';
    CHECK(cosine > 0.9999);
    CHECK(max_abs_err < 0.0002);
}

void parity(int m) {
    Stream stream;
    auto exercise = [&](mxfp8::Shape shape) {
        Problem p(shape);
        DeviceProblem d(p, stream);
        for (bool fused : {false, true}) {
            d.run(stream, fused);
            p.reference(fused);
            compare(p, d.y.download(stream));
        }
        // Reuse the residual buffer as output.
        check_cuda(mxfp8::launch(shape, d.weights.data, d.scales.data, d.x.data,
                                 d.residual.data, d.residual.data, stream.handle));
        compare(p, d.residual.download(stream));
    };
    for (int n : target_n) exercise({m, n, target_k});
    exercise({m, 11, 32 * 51}); // partial CTA and a tail crossing the 512-byte boundary
}

void codes() {
    Stream stream;
    Problem p({1, 512, 32});
    std::fill(p.weights.begin(), p.weights.end(), 0);
    std::fill(p.x.begin(), p.x.end(), 1.f);
    for (int i = 0; i < 256; ++i) {
        p.weights[32 * i + i % 32] = static_cast<mxfp8::Byte>(i);
        p.scales[i] = 127;
        p.weights[32 * (i + 256) + i % 32] = 0x38; // +1
        p.scales[i + 256] = static_cast<mxfp8::Byte>(i);
    }
    DeviceProblem d(p, stream);
    d.run(stream);
    p.reference();
    const auto result = d.y.download(stream);
    for (std::size_t i = 0; i < p.y.size(); ++i) {
        CHECK(std::isnan(p.y[i]) ? std::isnan(result[i]) : result[i] == p.y[i]);
    }
}

void local_bytes() {
    for (int m : all_m) {
        std::size_t bytes = 1;
        check_cuda(mxfp8::query_kernel_local_bytes(m, bytes));
        std::cout << "M=" << m << " localSizeBytes=" << bytes << '\n';
        CHECK(bytes == 0);
    }
}

// Invalid arguments must be rejected before any runtime call, even without a GPU.
void invalid_inputs() {
    using mxfp8::launch;
    alignas(16) mxfp8::Byte w[32]{};
    alignas(16) float x[32]{};
    float y{};
    constexpr mxfp8::Shape shape{1, 1, 32};
    CHECK(launch({3, 1, 32}, w, w, x, &y) == cudaErrorInvalidValue);
    CHECK(launch({1, 0, 32}, w, w, x, &y) == cudaErrorInvalidValue);
    CHECK(launch({1, 1, 31}, w, w, x, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, w + 1, w, x, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, w, w, x + 1, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, nullptr, w, x, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, w, nullptr, x, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, w, w, nullptr, &y) == cudaErrorInvalidValue);
    CHECK(launch(shape, w, w, x, nullptr) == cudaErrorInvalidValue);
    std::size_t bytes{};
    CHECK(mxfp8::query_kernel_local_bytes(3, bytes) == cudaErrorInvalidValue);
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};

    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }

    void capture(const Stream& stream, auto record) {
        stream.wait();
        check_cuda(cudaStreamBeginCapture(stream.handle, cudaStreamCaptureModeGlobal));
        record();
        check_cuda(cudaStreamEndCapture(stream.handle, &graph));
    }
};

void graph_replay() {
    Stream stream;
    for (int m : all_m) {
        Problem p({m, 1536, target_k});
        DeviceProblem d(p, stream);
        for (bool fused : {false, true}) {
            Graph g;
            g.capture(stream, [&] { d.run(stream, fused); });
            check_cuda(cudaGraphInstantiate(&g.exec, g.graph, 0));
            for (int replay = 0; replay < 2; ++replay) {
                // If the graph does no work, both replays cannot match.
                if (replay == 1) {
                    for (auto& v : p.x) v = -v;
                    d.x.upload(p.x, stream.handle);
                }
                check_cuda(cudaGraphLaunch(g.exec, stream.handle));
                p.reference(fused);
                compare(p, d.y.download(stream));
            }
        }
    }
}

void no_alloc() {
    Stream stream;
    Problem p({8, 11, target_k});
    DeviceProblem d(p, stream);
    Graph g;
    // Global capture rejects synchronization and unsafe runtime calls.
    // Stream-ordered allocation/free would appear as extra graph nodes.
    g.capture(stream, [&] {
        for (int m : all_m) {
            d.shape.m = m;
            d.run(stream, false);
            d.run(stream, true);
        }
    });
    std::size_t count = 0;
    check_cuda(cudaGraphGetNodes(g.graph, nullptr, &count));
    CHECK(count == 2 * all_m.size());
    std::vector<cudaGraphNode_t> nodes(count);
    check_cuda(cudaGraphGetNodes(g.graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        check_cuda(cudaGraphNodeGetType(node, &type));
        CHECK(type == cudaGraphNodeTypeKernel);
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 1;
    const std::string_view name = argv[1];
    if (name == "invalid_inputs") {
        invalid_inputs();
        return 0;
    }
    if (!support::select_device()) return 77;
    if (name == "codes") codes();
    else if (name == "local_bytes") local_bytes();
    else if (name == "graph") graph_replay();
    else if (name == "no_alloc") no_alloc();
    else if (name.starts_with("parity_m") && name.size() == 9) parity(name.back() - '0');
    else return 1;
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
