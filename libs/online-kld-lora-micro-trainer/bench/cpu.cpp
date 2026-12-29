#include "../support/synthetic.hpp"
#include <array>
#include <chrono>
#include <iostream>

int main() {
    using namespace example;
    constexpr int steps = 40;
    const auto a = schedule(steps);
    for (int rank : {16, 32, 64}) {
        CpuRun run({32, 128, 2048, rank, 1.0});
        constexpr auto loss = Loss::ForwardKL;
        std::array<double, steps> trace{};
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < steps; ++i) trace[i] = run.step(loss, a, i + 1);
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
        std::cout << "CPU FP64 32x128->2048 r=" << rank;
        for (int i = 0; i < steps; i += 10) std::cout << "  KL[" << i << "]=" << trace[i];
        std::cout << "  KL[" << steps << "]=" << run.evaluate(loss)
                  << "  " << elapsed / steps << " ms/step\n";
    }
}
