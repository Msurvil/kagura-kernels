// SPDX-License-Identifier: MIT
#include "mxfp8/mxfp8.hpp"
#include "../support/device.hpp"

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {
using namespace mxfp8;
using support::Buffer;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (false)

void parity_dequant() {
    constexpr int count = 256 * 8 + 1;
    std::vector<BlockMXFP8> w(count);
    std::vector<BFloat16> expected(count * block_size), actual(expected.size());
    for (int i = 0; i < count; ++i) {
        w[i].scale = static_cast<std::uint8_t>(i / 8);
        for (int j = 0; j < 32; ++j)
            w[i].values[j] = static_cast<std::uint8_t>(i * 32 + j);
        dequantize_bf16(w[i], std::span<BFloat16, 32>(expected.data() + i * 32, 32));
    }
    for (std::size_t offset : {0u, 1u}) {
        Buffer<BlockMXFP8> packed(w.size() + offset);
        Buffer<BFloat16> out(actual.size() + offset);
        packed.upload(w, offset);
        CUDA_CHECK(mxfp8::cuda::dequantize_bf16(packed.get() + offset, out.get() + offset, count));
        out.download(actual, offset);
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "scale=%u code=%u got=%04x expected=%04x\n",
                             unsigned(w[i / 32].scale), unsigned(w[i / 32].values[i % 32]),
                             unsigned(actual[i]), unsigned(expected[i]));
                std::exit(1);
            }
        }
    }
}

void parity_gemm(int m, int n, int k) {
    // Dyadic inputs with small exact sums make bit-exact comparison possible
    // despite the Tensor Core and cross-warp reduction order.
    std::vector<BFloat16> x(m * k), dense(n * k);
    std::vector<BlockMXFP8> w(n * (k / 32));
    std::vector<float> expected(m * n), actual(m * n);
    unsigned state = 17;
    auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (auto& a : x) a = to_bf16(float(int(next() % 7) - 3));
    constexpr std::array<std::uint8_t, 12> codes{
        0, 0x80, 1, 0x87, 0x08, 0x90, 0x20, 0xbf, 0x38, 0xb8, 0x40, 0x94};
    for (std::size_t i = 0; i < w.size(); ++i) {
        w[i].scale = static_cast<std::uint8_t>(126 + next() % 3);
        for (auto& code : w[i].values) code = codes[next() % codes.size()];
        dequantize_bf16(w[i], std::span<BFloat16, 32>(dense.data() + i * 32, 32));
    }
    CHECK(reference_gemm(x.data(), w.data(), expected.data(), m, n, k));
    Buffer<BlockMXFP8> dw(w.size());
    Buffer<BFloat16> dx(x.size()), db(dense.size());
    Buffer<float> dy(actual.size());
    dx.upload(x);
    dw.upload(w);
    db.upload(dense);
    for (const bool packed : {true, false}) {
        CUDA_CHECK(cudaMemset(dy.get(), 0xff, actual.size() * sizeof(float)));
        if (packed)
            CUDA_CHECK(mxfp8::cuda::gemm(dx.get(), dw.get(), dy.get(), m, n, k));
        else
            CUDA_CHECK(mxfp8::cuda::gemm_bf16(dx.get(), db.get(), dy.get(), m, n, k));
        dy.download(actual);
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "%s M=%d N=%d K=%d at %zu got=%g expected=%g\n",
                             packed ? "MX" : "BF16", m, n, k, i, actual[i], expected[i]);
                std::exit(1);
            }
        }
    }
}

void graph() {
    constexpr int n = 17, k = 32;
    std::vector<BlockMXFP8> w(n);
    for (auto& block : w) {
        block.scale = 127;
        for (auto& code : block.values) code = 0x38;
    }
    Buffer<BlockMXFP8> dw(w.size());
    Buffer<BFloat16> dx(128 * k), db(n * k);
    Buffer<float> decode(n), dense(128 * n);
    dw.upload(w);

    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(mxfp8::cuda::dequantize_bf16(dw.get(), db.get(), n, stream));
    CUDA_CHECK(mxfp8::cuda::gemm(dx.get(), dw.get(), decode.get(), 1, n, k, stream));
    CUDA_CHECK(mxfp8::cuda::gemm(dx.get(), dw.get(), dense.get(), 128, n, k, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    std::array<cudaGraphNode_t, 3> nodes{};
    std::size_t count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    CHECK(count == nodes.size());
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        CHECK(type == cudaGraphNodeTypeKernel);
    }
#if CUDART_VERSION >= 11040
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
#endif
    std::vector<float> first(n), all(128 * n);
    std::vector<BFloat16> unpacked(n * k);
    for (float value : {1.0f, -2.0f}) {
        dx.upload(std::vector<BFloat16>(128 * k, to_bf16(value)));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        decode.download(first);
        dense.download(all);
        db.download(unpacked);
        for (auto v : first) CHECK(v == k * value);
        for (auto v : all) CHECK(v == k * value);
        for (auto v : unpacked) CHECK(v == to_bf16(1));
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

void invalid() {
    Buffer<BFloat16> x(32);
    Buffer<BlockMXFP8> w(1);
    Buffer<float> y(1);
    CHECK(mxfp8::cuda::gemm(x.get(), w.get(), y.get(), 9, 1, 32) == cudaErrorInvalidValue);
    CHECK(mxfp8::cuda::gemm(x.get(), w.get(), y.get(), 1, 1, 33) == cudaErrorInvalidValue);
    CHECK(mxfp8::cuda::gemm(x.get() + 1, w.get(), y.get(), 1, 1, 32) == cudaErrorInvalidValue);
    CHECK(mxfp8::cuda::gemm(nullptr, w.get(), y.get(), 1, 1, 32) == cudaErrorInvalidValue);
    CHECK(mxfp8::cuda::dequantize_bf16(w.get(), x.get(), 0) == cudaErrorInvalidValue);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (!support::select_device()) {
        std::puts("Skipped. Requires a CUDA device compatible with sm_86.");
        return 77;
    }
    const std::string_view name(argv[1]);
    if (name == "dequant") parity_dequant();
    else if (name == "graph") graph();
    else if (name == "invalid") invalid();
    else if (name.starts_with('m')) {
        int m = 0;
        const auto end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + 1, end, m);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return 2;
        parity_gemm(m, 1, 32);
        parity_gemm(m, 71, 224);
        parity_gemm(m, 128, 1024);
    } else return 2;
}
