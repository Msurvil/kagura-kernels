// SPDX-License-Identifier: MIT
#include "../support/gpu.hpp"

#include <iostream>
#include <string_view>

namespace {
using sample::BF;
using sample::require;

void parity() {
    double split_error = 0, host_error = 0, matrix_error = 0;
    for (int m : sample::batches) {
        for (int h : sample::widths) {
            for (int n : {4, 8, 20}) {
                mhc::Config c{m, h, n};
                sample::Data<BF> d(c);
                if (n == 20) {
                    d.layer.logits = {{50,-50,-50,-50, 50,50,-50,-50,
                                       -50,-50,50,-50, -50,-50,-50,50}};
                }
                sample::Result<BF> host(c), split(c), fused(c);
                mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, host.pre(d));
                mhc::mhc_post_expand_residual(c, d.layer, host.post(d));
                sample::gpu::Workspace device(d);
                device.layer(d, true, false);
                device.read(fused);
                device.layer(d, false, false);
                device.read(split);
                require(sample::marginal_error(fused.matrix) < 1e-5, "GPU marginal error");
                for (int i = 0; i < 16; ++i) {
                    const float v = fused.matrix.data[i];
                    require(v == split.matrix.data[i], "split vs fused matrix");
                    matrix_error = std::max(matrix_error, std::abs(double(v) - host.matrix.data[i]));
                }
                split_error = std::max({split_error, sample::max_error(split.norm, fused.norm),
                                        sample::max_error(split.y, fused.y)});
                host_error = std::max({host_error, sample::max_error(host.norm, fused.norm),
                                       sample::max_error(host.y, fused.y)});
            }
        }
    }
    std::cout << "max_abs_err CUDA split/fused=" << split_error
              << " CPU/CUDA=" << host_error << " H_res=" << matrix_error << '\n';
    require(split_error < 1e-3 && host_error < 1e-3 && matrix_error < 1e-5, "CUDA parity");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    if (!sample::gpu::select_device()) {
        std::cout << "No compatible CUDA device or driver\n";
        return 77;
    }
    const std::string_view name = argv[1];
    if (name == "parity") parity();
    else if (name == "resources") {
        std::size_t bytes = 0;
        sample::gpu::check(mhc::cuda::local_memory_bytes(&bytes));
        std::cout << "max local bytes/thread=" << bytes << '\n';
        require(bytes == 0, "kernel uses local memory");
    } else return 2;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
