#include "common.hpp"

#include <chrono>

int main() {
    using clock = std::chrono::steady_clock;
    std::puts("CPU packed FP32, single thread, median of 7 warmed calls");
    for (auto s : benchmark::cases(2)) {
        fixture::Data data(s);
        const auto batch = data.batch();
        if (!dual_moe::gemv_cpu(batch)) {
            return 1;
        }
        std::array<double, 7> times;
        for (double& t : times) {
            const auto start = clock::now();
            if (!dual_moe::gemv_cpu(batch)) {
                return 1;
            }
            t = std::chrono::duration<double>(clock::now() - start).count();
        }
        if (!std::isfinite(data.output.back())) {
            return 1;
        }
        std::sort(times.begin(), times.end());
        benchmark::report(s, times[times.size() / 2]);
    }
}
