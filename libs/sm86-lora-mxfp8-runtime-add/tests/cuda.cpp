#include "../support/cuda.hpp"
#include "parity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace {

using namespace sm86_lora;
using gpu::check;
using gpu::require;

void invalid() {
    float value = 1;
    std::uint8_t byte = 0;
    const Layer layer{1, &value, &byte, &byte, &value};
    Adapter state{};
    require(run_async({}) == cudaErrorInvalidValue, "Accepted invalid layer");
    require(run_async(layer, &state) == cudaErrorInvalidValue, "Accepted missing workspace");
    require(set_adapter_async(nullptr, {}) == cudaErrorInvalidValue, "Accepted null device state");
    for (const auto bad : {Adapter{&value, &value, 24, 1}, Adapter{nullptr, &value, 8, 1},
                           Adapter{&value, nullptr, 32, 1},
                           Adapter{&value, &value, 64, std::numeric_limits<float>::infinity()}})
        require(set_adapter_async(&state, bad) == cudaErrorInvalidValue, "Accepted bad adapter");
}

void parity(cudaStream_t stream) {
    sample::Problem host;
    gpu::Problem device(host);
    for (int m = 1; m <= max_batch; ++m) {
        const auto layer = device.layer(m);
        for (int r : {0, 8, 16, 32, 64}) {
            const float scale = m % 2 ? -0.75f : 0.5f;
            check(cudaMemsetAsync(layer.y, 0xff, host.y.size() * sizeof(float), stream));
            if (r) {
                check(set_adapter_async(device.state.data(), device.adapter(r, scale), stream));
                check(run_async(layer, device.state.data(), device.workspace.data(), stream));
            } else {
                check(run_async(layer, nullptr, nullptr, stream));
            }
            require(reference(host.layer(m), host.adapter(r, scale)), "Invalid reference");
            check(cudaStreamSynchronize(stream));
            const auto got = device.y.read();
            test::compare(got, host.y, m, r);
            require(std::all_of(got.begin() + m * N, got.end(),
                                [](float v) { return std::isnan(v); }),
                    "Output overrun");
        }
    }
    require(device.weights.read() == host.weights && device.scales.read() == host.scales,
            "Base changed during inference");
    require(device.a.read() == host.a && device.b.read() == host.b, "Adapter was modified");
}

void special(cudaStream_t stream) {
    sample::Problem host(1);
    std::fill(host.x.begin(), host.x.end(), 1.0f);
    std::fill(host.weights.begin(), host.weights.end(), 0);
    std::fill(host.scales.begin(), host.scales.end(), 127);
    // An isolated nonzero term removes reduction order from the codec test.
    for (int i = 0; i < 256; ++i) {
        host.weights[i * K + K - 1] = static_cast<std::uint8_t>(i);
        host.weights[(256 + i) * K] = 0x38;
        host.scales[(256 + i) * blocks_per_row] = static_cast<std::uint8_t>(i);
    }
    gpu::Problem device(host);
    check(run_async(device.layer(1), nullptr, nullptr, stream));
    check(cudaStreamSynchronize(stream));
    const auto got = device.y.read();
    require(reference(host.layer(1)), "Invalid reference");
    for (int i = 0; i < 512; ++i)
        require(got[i] == host.y[i] || (std::isnan(got[i]) && std::isnan(host.y[i])),
                "GPU codec mismatch");
}

void graph(cudaStream_t stream) {
    constexpr int m = 3;
    sample::Problem host(m);
    gpu::Problem d(host);
    gpu::Buffer<Adapter> second_state(1);
    gpu::Buffer<float> second_y(m * N);
    Layer second = d.layer(m);
    second.y = second_y.data();
    check(set_adapter_async(d.state.data(), {}, stream));
    check(set_adapter_async(second_state.data(), d.adapter(32), stream));
    check(run_async(d.layer(m), nullptr, nullptr, stream));
    check(cudaStreamSynchronize(stream));
    const auto base = d.y.read();
    const gpu::Graph captured(stream, 4, [&] {
        check(run_async(d.layer(m), d.state.data(), d.workspace.data(), stream));
        check(run_async(second, second_state.data(), d.workspace.data(), stream));
    });

    require(reference(host.layer(m), host.adapter(32)), "Invalid reference");
    const auto fixed = host.y;
    auto replay = [&](Adapter gpu_adapter, Adapter cpu_adapter) {
        check(set_adapter_async(d.state.data(), gpu_adapter, stream));
        check(cudaMemsetAsync(d.y.data(), 0xff, m * N * sizeof(float), stream));
        check(cudaMemsetAsync(second.y, 0xff, m * N * sizeof(float), stream));
        captured.replay(stream);
        check(cudaStreamSynchronize(stream));
        require(reference(host.layer(m), cpu_adapter), "Invalid reference");
        const auto got = d.y.read();
        test::compare(got, host.y, m, cpu_adapter.rank);
        test::compare(second_y.read(), fixed, m, 32);
        if (!cpu_adapter.rank || cpu_adapter.scale == 0)
            require(got == base, "Disabled output differs from bare GPU GEMV");
    };
    replay({}, {});
    replay(d.adapter(64), host.adapter(64));
    replay(d.adapter(16, 0), host.adapter(16, 0));
    replay(d.adapter(8, -1.25f), host.adapter(8, -1.25f));
    // Swap both pointers without changing rank, scale, or graph parameters.
    replay({d.a.data() + 8 * K, d.b.data() + N * 8, 8, -1.25f},
           {host.a.data() + 8 * K, host.b.data() + N * 8, 8, -1.25f});
    replay({}, {});
    require(d.weights.read() == host.weights && d.scales.read() == host.scales,
            "Graph replay modified base storage");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view name(argv[1]);
    if (name == "invalid") {
        invalid();
        return 0;
    }
    if (!gpu::select_device()) return 77;
    check(check_local_memory());
    if (name == "lmem") return 0;
    gpu::Stream stream;
    if (name == "parity") {
        parity(stream.handle);
        special(stream.handle);
    } else if (name == "graph") graph(stream.handle);
    else return EXIT_FAILURE;
}
