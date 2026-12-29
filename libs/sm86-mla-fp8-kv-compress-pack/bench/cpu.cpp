#include "common.hpp"

#include <chrono>
#include <cstdlib>

int main() {
    const auto rows = bench::inputs();
    std::array<mla::Slot, bench::capacity> ring{};
    std::uint32_t next = 0;
    unsigned checksum = 0;
    using clock = std::chrono::steady_clock;
    bench::header();
    for (unsigned m = 1; m <= mla::max_rows; ++m) {
        const auto batch = std::span(rows).first(m);
        auto run = [&](int iterations) {
            for (int i = 0; i < iterations; ++i) {
                if (!mla::pack(batch, ring, next)) std::abort();
            }
        };
        run(256);
        bench::Samples samples{};
        for (double& ns : samples) {
            const auto start = clock::now();
            run(bench::iterations);
            const auto duration = clock::now() - start;
            ns = std::chrono::duration<double, std::nano>(duration).count() / bench::iterations;
            for (const auto& slot : ring) checksum += slot.c_kv[0] + slot.k_pe[0];
        }
        bench::report(m, samples);
    }
    std::printf("checksum %u\n", checksum);
}
