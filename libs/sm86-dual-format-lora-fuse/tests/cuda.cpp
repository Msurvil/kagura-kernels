// SPDX-License-Identifier: MIT
#include "device.hpp"

#include <limits>
#include <string_view>

namespace {
using namespace device;

void parity(unsigned rank) {
    auto exact = exact_workload(rank);
    Run exact_run(exact);
    exact_run.enqueue();
    require(exact_run.read(exact) == 0, "exact workload fault");
    check_exact(exact);

    float worst = 0;
    for (unsigned m : {1u, 4u, 5u, 8u}) {
        for (auto at : types) {
            for (auto bt : types) {
                Workload w(m, rank, at, bt);
                Run run(w);
                Graph graph(run);
                for (auto mode : masks) {
                    w.set_mask(mode);
                    run.update(w);
                    graph.replay(run.stream);
                    const auto ref = expected(w);
                    require(run.read(w) == 0, "unexpected device fault");
                    worst = std::max(worst, compare(w, ref));
                }
            }
        }
    }
    std::printf("r=%u max_abs_err=%.9g\n", rank, static_cast<double>(worst));
}

void replay() {
    Workload w(2, 32, DType::bf16, DType::fp16);
    Run run(w);
    Graph graph(run);
    auto verify = [&] {
        run.update(w);
        graph.replay(run.stream);
        const auto ref = expected(w);
        require(run.read(w) == 0, "replay fault");
        compare(w, ref);
    };
    verify();
    // Remap a dynamic slot to a different pair of sliced adapters and
    // change its scale. Exercise a non-vector-aligned A start too.
    w.slots[64] = w.slots[7];
    ++w.slots[64].a_offset;
    ++w.slots[64].b_offset;
    w.slots[64].alpha_over_r = -2.0f;
    w.routes[0] = 64;
    verify();
    w.set_mask(Mask::mixed);
    w.slots[64] = {UINT64_MAX, UINT64_MAX, std::numeric_limits<float>::quiet_NaN()};
    w.base[0] = -0.0f;
    w.base[1] = std::bit_cast<float>(0x7fc12345u);
    verify();
    w.set_mask(Mask::none);
    verify();
    w.slots[64] = w.slots[0];
    w.set_mask(Mask::all);
    w.base[1] = 0.5f;
    verify();
}

void bounds() {
    Workload w(1, 16);
    Run run(w);
    auto invalid = run.p;
    --invalid.out_f32.size;
    require(launch(invalid, run.stream) == cudaErrorInvalidValue, "short output accepted");
    w.routes[0] = UINT32_MAX;
    w.slots[7].a_offset = UINT64_MAX;
    ++w.slots[0].b_offset;
    w.routes[2] = 0;
    w.slots[32].alpha_over_r = std::numeric_limits<float>::infinity();
    run.update(w);
    run.enqueue();
    require(run.read(w) == (invalid_route | invalid_offset | invalid_scale), "wrong fault mask");
    require(std::memcmp(w.out.data(), w.base.data(), 4 * intermediate * sizeof(float)) == 0,
            "invalid rows modified");
    require(w.out.back() != w.base.back(), "valid row skipped");
}

}  // namespace

int main(int argc, char** argv) try {
    if (!select_gpu()) {
        std::puts("No compatible CUDA device");
        return 77;
    }
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "rank16") parity(16);
    else if (name == "rank32") parity(32);
    else if (name == "rank64") parity(64);
    else if (name == "replay") replay();
    else if (name == "bounds") bounds();
    else throw std::runtime_error("unknown test");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
