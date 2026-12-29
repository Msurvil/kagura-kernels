// SPDX-License-Identifier: MIT
#include "device.hpp"

#include <string_view>

namespace {

using namespace mxfp8;
using test::check;

void validation() {
    // All of these must be rejected before contacting the driver.
    alignas(16) std::uint8_t w[64]{};
    alignas(16) float x[64]{};
    float r{}, y{}, tmp[2]{};
    const Group g{w, w, x};
    const Problem valid{{1, 1, 32, 32}, g, g, &r, &y};
    const auto reject = [](cudaError_t status) {
        if (status != cudaErrorInvalidValue) {
            throw std::runtime_error("Expected cudaErrorInvalidValue");
        }
    };
    auto p = valid;
    ++p.wo_a.weights;
    reject(fused_cuda(p));
    p = valid;
    ++p.wo_b.x;
    reject(unfused_cuda(p, tmp, 2));
    reject(unfused_cuda(valid, tmp, 1));
    reject(unfused_cuda(valid, nullptr, 2));
    reject(unfused_cuda(valid, x, 2));
    p = valid;
    p.shape.m = 9;
    reject(fused_cuda(p));
}

void parity(test::Data& d) {
    if (!fused_cpu(d.view())) {
        throw std::runtime_error("Invalid host fixture");
    }
    test::DeviceData device(d);
    for (bool fused : {true, false}) {
        check(cudaMemsetAsync(device.p.y, 0xff, d.y.size() * sizeof(float), device.stream.handle));
        device.launch(fused);
        const auto actual = device.download();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            test::equal(actual[i], d.y[i], i);
        }
    }
}

void full_shape() {
    for (int m = 1; m <= 8; ++m) {
        test::Data d({m});
        d.randomize();
        parity(d);
    }
}

void edge_cases() {
    for (int m = 1; m <= 8; ++m) {
        test::Data d({m, 7, 32, 544});
        d.randomize();
        parity(d);
    }
    auto d = test::all_products();
    parity(d);
}

void graph(bool fused) {
    test::Data d({8, 19, 544, 1024});
    d.randomize();
    test::DeviceData device(d);
    const auto stream = device.stream.handle;
    device.p.y = device.residual.ptr;
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    device.launch(fused);
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    if (nodes != (fused ? 1u : 3u)) {
        throw std::runtime_error("Unexpected graph node count");
    }
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int replay = 0; replay < 3; ++replay) {
        if (!fused_cpu(d.view())) {
            throw std::runtime_error("Invalid host fixture");
        }
        check(cudaGraphLaunch(exec, stream));
        const auto actual = device.download();
        for (std::size_t i = 0; i < actual.size(); ++i) {
            test::equal(actual[i], d.y[i], i);
        }
        // The device aliases y and residual. Mirror that dependency on the CPU.
        d.residual = d.y;
    }
    check(cudaGraphExecDestroy(exec));
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name = argv[1];
    if (name == "validation") {
        validation();
        return 0;
    }
    if (!test::select_device()) {
        return 77;
    }
    check(mxfp8::check_cuda_resources());
    if (name == "parity") {
        full_shape();
    } else if (name == "edge_cases") {
        edge_cases();
    } else if (name == "graph") {
        graph(true);
        graph(false);
    } else if (name != "resources") {
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
