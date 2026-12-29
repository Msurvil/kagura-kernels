// SPDX-License-Identifier: MIT
#include "device_fixture.hpp"

#include <numeric>
#include <string_view>

namespace {
using namespace device_fixture;

void parity(int k) {
    // 17 heads exercises a partially populated CTA. The second sparse row
    // contains holes and the final split is entirely empty.
    Sample a({2, 17, 8, k ? 32 : 512, attention_scale}, {4096, k});
    if (k) {
        a.indices[1] = -1;
        std::fill(a.indices.end() - k / 8, a.indices.end(), -1);
    }
    DeviceSample d(a);
    const auto original = a.oracle();
    const auto unpacked = a.oracle(true);
    for (int splits : {1, 8}) {
        d.p.splits = splits;
        d.run();
        d.read(a);
        compare("CUDA vs original FP32", a.out, original, 2e-2f);
        compare("CUDA vs unpacked FP32", a.out, unpacked, 5e-5f);
    }
}

void finite_codes() {
    // Opposite, extreme RoPE logits select either the first or last token.
    // Every finite code, including each subnormal, occurs in both tokens.
    Sample a({8, 32, 8, 64, 1}, {3, 0});
    std::fill(a.q.begin(), a.q.end(), 0);
    std::fill(a.rope.begin(), a.rope.end(), 0);
    for (int i = 0; i < a.queries; ++i)
        a.rope[i * d_rope] = i % 2 ? -10000.0f : 10000.0f;
    std::fill(a.cs.begin(), a.cs.end(), 1);
    std::fill(a.ps.begin(), a.ps.end(), 1);
    std::fill(a.packed_pe.begin(), a.packed_pe.end(), 0);
    for (int t = 0; t < 3; ++t) {
        a.packed_pe[t * d_rope] = encode(static_cast<float>(t - 1));
        for (int i = 0; i < d_c; ++i) {
            const int code = (i + t) % 256;
            a.packed_c[t * d_c + i] =
                static_cast<std::uint8_t>((code & 127) == 127 ? 0 : code);
        }
    }
    DeviceSample d(a);
    d.run();
    d.read(a);
    check(a.out == a.oracle(true), "finite FP8 code or extreme logit mismatch");
}

void graph_replay() {
    Sample a({2, 4, 257, 128, attention_scale}, {2048, 2048});
    for (int r = 0; r < a.p.rows; ++r)
        std::iota(a.indices.begin() + r * 2048, a.indices.begin() + (r + 1) * 2048, 0);
    DeviceSample d(a);
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    check_cuda(cudaStreamCreate(&stream));
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    d.run(stream);
    check_cuda(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
    check_cuda(cudaGraphInstantiate(&exec, graph, 0));
#else
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
    auto replay = [&] {
        check_cuda(cudaMemcpyAsync(d.meta.data(), &a.m, sizeof(a.m), cudaMemcpyHostToDevice, stream));
        check_cuda(cudaGraphLaunch(exec, stream));
        check_cuda(cudaStreamSynchronize(stream));
        d.read(a);
        compare("graph replay vs FP32", a.out, a.oracle(), 2e-2f);
    };
    replay();
    const auto sparse = a.out;
    a.m.top_k = 0;
    replay();
    check(a.out == sparse, "identity index list differs from dense output");
    a.m = {137, 2048};
    std::fill(a.indices.begin() + 137, a.indices.end(), -1);
    d.indices.upload(a.indices.data(), a.indices.size());
    replay();
    check(std::all_of(a.out.begin() + a.p.heads * d_c, a.out.end(),
                      [](float v) { return v == 0; }), "fully padded row was not zero");
    check_cuda(cudaGraphExecDestroy(exec));
    check_cuda(cudaGraphDestroy(graph));
    check_cuda(cudaStreamDestroy(stream));
}

void resources() {
    Resources r{};
    check_cuda(kernel_resources(&r));
    std::printf("stage1 registers=%d local_bytes=%zu stage2 registers=%d local_bytes=%zu\n",
                r.stage1_registers, r.stage1_local_bytes, r.stage2_registers, r.stage2_local_bytes);
    check(!r.stage1_local_bytes && !r.stage2_local_bytes, "local memory in decode kernel");
}
} // namespace

int main(int argc, char** argv) try {
    using namespace device_fixture;
    if (!select_device()) {
        std::puts("CUDA tests require a compatible GPU (sm_86 or newer) and driver");
        return 77;
    }
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "resources") resources();
    else if (name == "dense") parity(0);
    else if (name == "sparse") parity(max_top_k);
    else if (name == "codes") finite_codes();
    else if (name == "graph") graph_replay();
    else throw std::runtime_error("expected a named CUDA test");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
