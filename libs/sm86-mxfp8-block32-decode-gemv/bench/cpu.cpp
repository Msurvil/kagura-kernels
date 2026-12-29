#include "../support/problem.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>

int main() {
    using namespace support;
    using Clock = std::chrono::steady_clock;
    constexpr int repeats = 3;
    std::printf("FP32 CPU reference, mean of %d iterations\n", repeats);
    std::puts(" M     N     K      us/call      GB/s      checksum");
    for (int n : target_n) {
        for (int m : bench_m) {
            Problem p({m, n, target_k});
            p.reference();
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i) p.reference();
            const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
            const double us = elapsed.count() / repeats;
            const double checksum = std::accumulate(p.y.begin(), p.y.end(), 0.0);
            std::printf("%2d %5d %5d %12.2f %9.3f %13.5f\n",
                        m, n, target_k, us, p.gb_per_second(us), checksum);
        }
    }
}
