// SPDX-License-Identifier: MIT
#include "cuda_workload.cuh"
#include "oracle.hpp"
#include <cstring>
#include <string_view>

namespace {
using namespace workload;

bool parity() {
    for (auto m : batches) {
        Data data(m);
        DeviceCase gpu(data);
        for (auto pattern : patterns) {
            data.route(pattern);
            gpu.direct(data);
            gpu.read(data);
            if (data.output != oracle::evaluate(data)) {
                std::fprintf(stderr, "Parity mismatch at M=%u pattern=%d\n", m, static_cast<int>(pattern));
                return false;
            }
        }
        data.slots[0] = UINT32_MAX;
        gpu.direct(data);
        gpu.read(data);
        for (unsigned r = 0; r < data.p.rows; ++r)
            if (!std::isnan(data.output[r])) return false;
    }
    return true;
}

bool graph() {
    Data data(5, 9, 768);
    DeviceCase gpu(data);
    DualFormatGraphRunner runner;
    if (runner.replay(gpu.stream) != cudaErrorInvalidValue) return false;
    check(runner.capture(data.p, gpu.buffers, gpu.stream));
    const auto original = runner.executable();
    if (!original || runner.update_slots_async({}, gpu.stream) != cudaErrorInvalidValue) return false;
    data.slots.back() = data.p.experts.n_core + data.p.experts.n_dynamic;
    if (runner.update_slots_async(gpu.stage(data), gpu.stream) != cudaErrorInvalidValue) return false;
    std::vector<float> baseline;
    for (unsigned i = 0; i < 6; ++i) {
        data.route(i % 2 == 0 ? Pattern::mixed : Pattern::reversed);
        check(runner.update_slots_async(gpu.stage(data), gpu.stream));
        check(runner.replay(gpu.stream));
        gpu.read(data);
        if (runner.executable() != original || data.output != oracle::evaluate(data)) return false;
        if (i == 0) baseline = data.output;
        const bool same = std::memcmp(baseline.data(), data.output.data(), baseline.size() * sizeof(float)) == 0;
        if (same != (i % 2 == 0)) return false;
    }
    return true;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    if (!workload::select_gpu()) {
        std::puts("No compatible CUDA device");
        return 77;
    }
    if (std::string_view(argv[1]) == "parity") return parity() ? 0 : 1;
    if (std::string_view(argv[1]) == "graph") return graph() ? 0 : 1;
    return 2;
} catch (cudaError_t error) {
    return workload::report_error(error);
}
