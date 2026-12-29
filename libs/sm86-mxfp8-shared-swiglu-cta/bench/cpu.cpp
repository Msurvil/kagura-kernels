#include "report.hpp"

#include <chrono>

int main() {
    using namespace sample;
    try {
        Fixture data;
        data.randomize();
        std::puts("CPU single-thread, median of 7 calls per path, one warmup");
        header();
        for (int m = 1; m <= max_tokens; ++m) {
            const auto p = data.problem(m);
            const auto scratch = std::span{data.scratch}.first(workspace_floats(m));
            auto run = [&](bool fuse) {
                const auto begin = std::chrono::steady_clock::now();
                const bool ok = fuse ? fused(p) : two_pass(p, scratch);
                const auto end = std::chrono::steady_clock::now();
                require(ok && std::isfinite(p.output.back()), "invalid CPU result");
                return std::chrono::duration<double, std::micro>(end - begin).count();
            };
            run(true);
            run(false);
            measure_pair<7>(m, run);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
