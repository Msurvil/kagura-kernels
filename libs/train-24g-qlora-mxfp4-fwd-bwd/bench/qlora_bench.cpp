#include "qlora/qlora.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace qlora;
using Clock = std::chrono::steady_clock;

constexpr std::size_t n = 2048, k = 2048, rank = 16;
constexpr int warmups = 2, repeats = 7;

struct Outputs {
    std::vector<float> y, da, db, dx;

    explicit Outputs(std::size_t batch)
        : y(batch * n), da(rank * k), db(n * rank), dx(batch * k) {}

    bool matches(const Outputs& other) const {
        auto same = [](const auto& a, const auto& b) {
            return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        return same(y, other.y) && same(da, other.da) && same(db, other.db) && same(dx, other.dx);
    }
};

struct Times {
    double forward, backward, pair;
};

Times measure(const Plan<float>& plan, Weights<float> weights, std::span<const float> x,
              std::span<const float> dy, Outputs& out, Workspace<float>& workspace) {
    std::array<double, repeats> fwd{}, bwd{}, pair{};
    for (int i = -warmups; i < repeats; ++i) {
        const auto start = Clock::now();
        plan.forward(weights, x, out.y, workspace);
        const auto split = Clock::now();
        plan.backward(weights, x, dy, {out.da, out.db, out.dx}, workspace);
        const auto end = Clock::now();
        if (i >= 0) {
            fwd[i] = std::chrono::duration<double>(split - start).count();
            bwd[i] = std::chrono::duration<double>(end - split).count();
            pair[i] = std::chrono::duration<double>(end - start).count();
        }
    }
    auto median = [](auto& times) {
        std::sort(times.begin(), times.end());
        return times[repeats / 2];
    };
    return {median(fwd), median(bwd), median(pair)};
}

} // namespace

int main() {
    std::mt19937 rng(20261229);
    std::vector<Block> base(n * (k / block_size));
    for (auto& block : base) {
        block.scale = static_cast<std::uint8_t>(120 + rng() % 5);
        for (auto& byte : block.data) byte = static_cast<std::uint8_t>(rng());
    }
    auto values = [&](std::size_t size) {
        std::vector<float> result(size);
        for (auto& item : result)
            item = (static_cast<int>(rng() % 65536) - 32768) * 0x1p-16f;
        return result;
    };
    auto a = values(rank * k), b = values(n * rank);
    Weights<float> weights{base, a, b};
    const bool native = avx2_available();
    std::printf("FP32 N=%zu K=%zu r=%zu alpha=16, %d warmups, median of %d, %s\n",
                n, k, rank, warmups, repeats, native ? "AVX2/FMA" : "scalar only");
    std::puts("batch fwd_ms bwd_ms pair_ms scalar_ms  GFLOP/s  GB/s speedup activation_B scratch_B");
    for (std::size_t batch = 1; batch <= 8; ++batch) {
        const Shape shape{n, k, rank, batch};
        const Plan<float> scalar(shape, 16, Backend::scalar);
        const Plan<float> plan(shape, 16);
        const Memory memory = plan.memory();
        auto x = values(batch * k), dy = values(batch * n);
        Outputs reference(batch), out(batch);
        std::vector<float> scratch(memory.backward_workspace_bytes / sizeof(float));
        Workspace<float> workspace(scratch);
        const Times baseline = measure(scalar, weights, x, dy, reference, workspace);
        Times t = baseline;
        if (native) {
            t = measure(plan, weights, x, dy, out, workspace);
            if (!reference.matches(out)) {
                std::fprintf(stderr, "bitwise mismatch at batch %zu\n", batch);
                return 1;
            }
        }

        // Matrix products only, including recomputation of Ax. One FMA counts as two.
        const double flops = 2.0 * batch * (2 * n * k + 4 * rank * k + 3 * n * rank);
        // Logical tensor bytes per pair, independent of cache and intermediate traffic.
        const double bytes = 2 * (memory.packed_bytes + memory.adapter_bytes)
                           + memory.adapter_gradient_bytes + memory.activation_bytes
                           + batch * k * sizeof(float);
        std::printf("%5zu %6.3f %6.3f %7.3f %9.3f %8.2f %5.2f %6.2fx %12zu %9zu\n",
                    batch, 1e3 * t.forward, 1e3 * t.backward, 1e3 * t.pair,
                    1e3 * baseline.pair, flops / t.pair * 1e-9, bytes / t.pair * 1e-9,
                    baseline.pair / t.pair, memory.activation_bytes, workspace.peak_bytes());
    }
}
