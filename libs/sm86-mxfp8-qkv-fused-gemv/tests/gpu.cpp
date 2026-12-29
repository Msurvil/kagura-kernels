#include "device.hpp"

#include <array>
#include <string_view>

namespace {

using namespace mxqkv;
using test::check;
using test::require;

// Validation must return before issuing any runtime calls, even on hosts
// with just the toolkit. The deliberately invalid views use host storage.
void invalid() {
    test::Inputs in(max_m);
    test::Outputs out(max_m);
    in.values.resize(value_count + 16);
    in.x.resize(max_m * k + 4);
    const auto aligned = [](auto span) {
        const auto address = reinterpret_cast<std::uintptr_t>(span.data());
        return span.subspan((16 - address % 16) % 16 / sizeof(span[0]));
    };
    auto base = in.problem(max_m, out);
    base.values = aligned(base.values);
    base.x = aligned(base.x);
    const auto reject = [](const Gemv& p) {
        require(launch_fused(p) == cudaErrorInvalidValue &&
                launch_separate(p) == cudaErrorInvalidValue, "CUDA validation");
    };
    reject({});
    auto p = base;
    p.m = max_m + 1;
    reject(p);
    p = base;
    p.values = p.values.subspan(1);
    require(p.valid(), "misaligned values must still have valid extents");
    reject(p);
    p = base;
    p.x = p.x.subspan(1);
    require(p.valid(), "misaligned x must still have valid extents");
    reject(p);
    p = base;
    p.v = p.v.first(max_m * nkv - 1);
    reject(p);
}

void graphs(const test::Device& device, const test::Inputs& in, const test::Outputs& expected) {
    const auto p = device.problem(5);
    auto changed = in.x;
    for (float& a : changed) {
        a = -a;
    }
    auto negated = expected;
    for (auto* output : {&negated.q, &negated.key, &negated.v}) {
        for (float& value : *output) {
            value = -value;
        }
    }
    for (bool separate : {false, true}) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal), "capture");
        check((separate ? launch_separate : launch_fused)(p, device.stream), "captured launch");
        check(cudaStreamEndCapture(device.stream, &graph), "end capture");
        std::array<cudaGraphNode_t, 3> nodes{};
        std::size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count), "node count");
        require(count == (separate ? 3u : 1u), "unexpected number of graph nodes");
        check(cudaGraphGetNodes(graph, nodes.data(), &count), "graph nodes");
        for (std::size_t i = 0; i < count; ++i) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(nodes[i], &type), "node type");
            require(type == cudaGraphNodeTypeKernel, "non-kernel node in hot path");
        }
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (bool replay : {false, true}) {
            device.x.upload(replay ? changed : in.x, device.stream);
            device.poison();
            check(cudaGraphLaunch(exec, device.stream), "graph launch");
            test::verify(device.read(p.m), replay ? negated : expected, p.m);
        }
        check(cudaGraphExecDestroy(exec), "destroy executable graph");
        check(cudaGraphDestroy(graph), "destroy graph");
    }
    device.x.upload(in.x, device.stream);
}

// Use exact single-term dot products to exercise every E4M3fn and E8M0
// encoding, including the two NaNs, overflow and gradual underflow.
void edge_cases(const test::Device& device) {
    test::Inputs in(1);
    std::fill(in.x.begin(), in.x.end(), 1.0f);
    for (int r = 0; r < rows; ++r) {
        const int col = (r * 31) % k;
        const int group = r / 256;
        in.values[r * k + col] = static_cast<std::uint8_t>(
            group % 3 == 0 ? r : (group % 3 == 1 ? 0x01 : 0xfe));
        in.scales[r * blocks_per_row + col / block_size] =
            static_cast<std::uint8_t>(group % 3 == 0 ? 127 : r);
    }
    test::Outputs expected(1);
    require(reference(in.problem(1, expected)), "edge reference");
    device.upload(in);
    device.poison();
    check(launch_fused(device.problem(1), device.stream), "edge launch");
    const auto out = device.read(1);
    auto equal = [](float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); };
    require(std::equal(out.q.begin(), out.q.end(), expected.q.begin(), equal) &&
            std::equal(out.key.begin(), out.key.end(), expected.key.begin(), equal) &&
            std::equal(out.v.begin(), out.v.end(), expected.v.begin(), equal), "edge outputs");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "invalid") {
        invalid();
        return 0;
    }
    if (!test::select_device()) {
        return 77;
    }
    test::Inputs in(max_m);
    in.randomize();
    const test::Device device(in);
    for (int m = 1; m <= max_m; ++m) {
        const auto p = device.problem(m);
        test::Outputs expected(m);
        require(reference(in.problem(m, expected)), "FP32 oracle");
        device.poison();
        check(launch_fused(p, device.stream), "fused");
        const auto fused = device.read(m);
        const double cosine = test::verify(fused, expected, m);
        device.poison();
        check(launch_separate(p, device.stream), "separate");
        require(fused == device.read(m), "fused and separate disagree");
        std::printf("CUDA M=%d minimum cosine=%.14f\n", m, cosine);
        if (m == 5) {
            graphs(device, in, expected);
        }
    }
    edge_cases(device);
}
