// SPDX-License-Identifier: MIT
#include "device.hpp"

#include <string_view>

namespace {
using namespace wkv;
using sample::check;

void oracle(const Request& r) {
    if (reference(r) != Status::success) throw std::runtime_error("invalid oracle request");
}

void parity(sample::Data& data, sample::Device& device, int m) {
    auto host = data.view(m);
    auto gpu = device.view(m);
    host.epsilon = gpu.epsilon = m % 2 ? default_epsilon : 0.03125f;
    oracle(host);
    for (bool split : {false, true}) {
        device.clear();
        device.launch(gpu, split);
        device.compare(host.output);
    }
}

void edges(sample::Data& data, sample::Device& device) {
    auto r = device.view(1);
    auto bad = r;
    bad.weights.codes = device.codes.view().subspan(1, weight_count);
    if (gpu::fused(bad, device.counter.view(), device.stream) != cudaErrorInvalidValue ||
        gpu::separate(bad, device.expanded.view(), device.stream) != cudaErrorInvalidValue ||
        gpu::fused(r, {}, device.stream) != cudaErrorInvalidValue ||
        gpu::separate(r, r.output, device.stream) != cudaErrorInvalidValue)
        throw std::runtime_error("invalid device request accepted");

    std::fill(data.codes.begin(), data.codes.end(), 0);
    std::fill(data.scales.begin(), data.scales.end(), 127);
    std::fill(data.input.begin(), data.input.end(), 1.0f);
    std::fill(data.gate.begin(), data.gate.end(), std::numeric_limits<float>::infinity());
    data.codes[31] = 0x01;
    data.scales[0] = 0;
    data.codes[input_size + 32] = 0xfe;
    data.scales[blocks_per_row + 1] = 120;
    data.codes.back() = 0x38;
    data.gate[2] = -std::numeric_limits<float>::infinity();
    data.gate[3] = std::numeric_limits<float>::quiet_NaN();
    device.upload(data);
    parity(data, device, 1);
    data.scales.back() = 255;
    device.upload(data);
    parity(data, device, 1);
    data.scales.back() = 128;
    data.codes.back() = 0xff;
    device.upload(data);
    parity(data, device, 1);
}

void graph(sample::Data& data, sample::Device& device, bool split) {
    auto params = device.view(max_tokens);
    device.upload(data);
    check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeGlobal));
    device.launch(params, split);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(device.stream, &graph));
    std::size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    if (count != (split ? 3u : 1u)) throw std::runtime_error("wrong capture node count");
    cudaGraphExec_t exec{};
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    for (int replay = 0; replay < 2; ++replay) {
        data.input[0] += 1.0f;
        device.upload(data);
        auto host = data.view(max_tokens);
        oracle(host);
        device.clear();
        for (int i = 0; i < 5; ++i) check(cudaGraphLaunch(exec, device.stream));
        device.compare(host.output);
    }
    check(cudaGraphExecDestroy(exec));
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (!sample::select_device()) return 77;
    sample::check(wkv::gpu::verify_no_local_memory());
    if (name == "resources") return 0;

    sample::Device device;
    sample::Data data;
    data.generate(28);
    if (name == "parity") {
        device.upload(data);
        for (int m = 1; m <= wkv::max_tokens; ++m) parity(data, device, m);
    } else if (name == "edges") {
        edges(data, device);
    } else if (name == "graph") {
        graph(data, device, false);
        graph(data, device, true);
    } else return 2;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "CUDA test failed: %s\n", e.what());
    return 1;
}
