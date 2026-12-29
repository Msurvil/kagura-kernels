#include "mixed_workload.hpp"

#include <iomanip>
#include <iostream>

int main() {
    const auto baseline = workload::run(false);
    const auto limited = workload::run(true);
    if (baseline.foreground_us.size() != limited.foreground_us.size() ||
        limited.foreground_us.empty()) {
        std::cerr << "Foreground sample count mismatch\n";
        return 1;
    }

    std::cout << "Simulated FIFO device, QD " << workload::device_depth
              << ", seed 12345, " << workload::duration_us / 1'000'000
              << " s measured, " << limited.foreground_us.size() << " foreground reads\n"
              << "Metric           Unthrottled   Throttled   Reduction\n"
              << std::fixed << std::setprecision(2);
    for (const unsigned percent : {50U, 95U, 99U}) {
        const auto before = baseline.percentile(percent);
        const auto after = limited.percentile(percent);
        const auto reduction = 100.0 * (1.0 - static_cast<double>(after) / static_cast<double>(before));
        std::cout << "FG p" << percent << " (us)" << std::setw(17) << before
                  << std::setw(12) << after << std::setw(11) << reduction << "%\n";
    }
    std::cout << "BG MB/s" << std::setw(20) << baseline.background_mb_s()
              << std::setw(12) << limited.background_mb_s() << '\n';
}
