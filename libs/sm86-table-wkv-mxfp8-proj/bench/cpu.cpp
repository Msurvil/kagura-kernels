// SPDX-License-Identifier: MIT
#include "../tests/data.hpp"
#include "metrics.hpp"

#include <chrono>
#include <string_view>

int main(int argc, char** argv) try {
    const bool quick = argc == 2 && std::string_view(argv[1]) == "--quick";
    if (argc > 1 && !quick) return 2;
    const int samples = quick ? 1 : 7;
    sample::Data data;
    data.generate();
    std::vector<float> scratch(wkv::weight_count);
    std::vector<float> split(data.output.size());
    std::printf("CPU steady_clock, median of %d, one warmup per path\n", samples);
    bench::header();
    for (int m = 1; m <= (quick ? 1 : wkv::max_tokens); ++m) {
        auto f = data.view(m);
        auto s = f;
        s.output = std::span(split).first(f.output.size());
        auto measure = [&](bool separate) {
            using clock = std::chrono::steady_clock;
            const auto begin = clock::now();
            const auto status = separate ? wkv::separate(s, scratch) : wkv::fused(f);
            const auto end = clock::now();
            if (status != wkv::Status::success) throw std::runtime_error("invalid CPU request");
            return std::chrono::duration<double, std::micro>(end - begin).count();
        };
        measure(false);
        measure(true);
        sample::exact(f.output, s.output);
        std::vector<double> times[2];
        for (int i = 0; i < samples; ++i) {
            for (bool path : {bool(i % 2), !bool(i % 2)}) times[path].push_back(measure(path));
        }
        sample::exact(f.output, s.output);
        bench::report(m, bench::median(times[0]), bench::median(times[1]));
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
