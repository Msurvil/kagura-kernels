#include "report.hpp"

#include <chrono>

int main() {
    try {
        std::puts("CPU, median of 7 samples, one chain per sample");
        sample::header();
        for (int m = 1; m <= mhc::max_tokens; ++m) {
            sample::Data data(m, sample::layers);
            const auto views = data.views();
            sample::cpu_chain(views, false);
            const auto expected = data.odd;
            sample::cpu_chain(views, true);
            sample::compare(data.odd, expected);

            sample::report<7>(m, [&](bool fuse) {
                using clock = std::chrono::steady_clock;
                const auto start = clock::now();
                sample::cpu_chain(views, fuse);
                const auto stop = clock::now();
                sample::compare(data.odd, expected);
                return std::chrono::duration<double, std::micro>(stop - start).count();
            });
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
