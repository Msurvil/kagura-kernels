#include "gpu.hpp"

#include <cuda_bf16.h>

#include <string_view>

namespace {

using namespace sample;

// The CUDA headers supply host conversions even on a machine without a driver.
void host_bf16() {
    for (std::uint32_t top = 0; top < 65536; ++top) {
        for (auto tail : {0U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
            const auto value = std::bit_cast<float>((top << 16) | tail);
            const __nv_bfloat16_raw cuda_value = __float2bfloat16_rn(value);
            if (cuda_value.x != bf16::from_float(value).bits) {
                throw std::runtime_error("CUDA host BF16 mismatch");
            }
        }
    }
}

void parity(cudaStream_t stream, bool edges) {
    for (int m = 1; m <= max_tokens; ++m) {
        Data host(m);
        if (edges) edge_inputs(host);
        for (const bool mixed : {true, false}) {
            DeviceData gpu(host);
            auto ref = host.views().layer();
            auto op = gpu.views.layer();
            if (!mixed) {
                ref.mix = {};
                op.mix = {};
            }
            if (!split(ref, host.views().scratch)) throw std::runtime_error("bad reference input");
            for (auto dst : {op.output, gpu.views.odd, gpu.views.scratch.sum,
                             gpu.views.scratch.expanded}) {
                check(cudaMemsetAsync(dst.data(), 0xa5, dst.size_bytes(), stream));
            }
            check(launch_split(op, gpu.views.scratch, stream));
            verify(stream, gpu.views.scratch.sum, host.sum);
            verify(stream, gpu.views.scratch.expanded, host.expanded);
            verify(stream, op.output, ref.output);

            op.output = gpu.views.odd;
            check(launch_fused(op, stream));
            verify(stream, op.output, ref.output);
            op.output = gpu.views.residual;
            check(launch_fused(op, stream));
            verify(stream, op.output, ref.output);
            check(cudaMemcpyAsync(op.output.data(), host.residual.data(), op.output.size_bytes(),
                                  cudaMemcpyHostToDevice, stream));
            check(launch_split(op, gpu.views.scratch, stream));
            verify(stream, op.output, ref.output);

            if (launch_fused({}, stream) != cudaErrorInvalidValue ||
                launch_split(op, {}, stream) != cudaErrorInvalidValue) {
                throw std::runtime_error("invalid CUDA arguments accepted");
            }
        }
    }
}

void graph_test(cudaStream_t stream) {
    for (int m : {1, max_tokens}) {
        Data host(m, layers);
        DeviceData gpu(host);
        cpu_chain(host.views(), false);
        for (bool fuse : {false, true}) {
            Graph graph(stream, gpu.views, layers, fuse);
            for (int replay = 0; replay < 2; ++replay) {
                check(cudaMemsetAsync(gpu.views.odd.data(), 0xa5, gpu.views.odd.size_bytes(), stream));
                graph.launch(stream);
                verify(stream, gpu.views.odd, host.odd);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "host_bf16") {
            host_bf16();
            return 0;
        }
        if (!sample::available()) return 77;
        if (name == "local_memory") return 0;
        sample::Stream stream;
        if (name == "parity" || name == "edges") parity(stream.handle, name == "edges");
        else if (name == "graph") graph_test(stream.handle);
        else throw std::runtime_error("unknown test name");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
