#include "fixtures.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>

namespace {
unsigned parameter(const char* text, unsigned maximum) {
    std::string_view s(text);
    unsigned n = 0;
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, n);
    fixtures::check(result.ec == std::errc{} && result.ptr == end && n && n <= maximum,
                    "invalid benchmark parameter");
    return n;
}
}

int main(int argc, char** argv) {
    using namespace fixtures;
    using Clock = std::chrono::steady_clock;
    try {
        check(argc <= 4, "usage: bench_st_repack [weight-MiB [threads [pool-MiB]]]");
        u64 mib = argc > 1 ? parameter(argv[1], 8192) : 128;
        Directory dir("bench");
        auto opts = indexed(dir.path);
        if (argc > 2) opts.num_threads = parameter(argv[2], 32);
        if (argc > 3) opts.buffer_bytes = parameter(argv[3], 256) * (1u << 20);
        large_model(dir.path, (mib << 20) / (16 * 16));
        auto start = Clock::now();
        auto stats = repack(opts);
        double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        check(stats.complete && stats.written == 16 && stats.bytes_written == (mib << 20) / 16 * 17,
              "incomplete benchmark");
        double mbps = static_cast<double>(stats.bytes_written) / 1e6 / seconds;
        std::cout << std::fixed << std::setprecision(3)
                  << "MXFP4 repack including journal and read-back\n"
                  << "payload_bytes=" << stats.bytes_written << " pool_bytes=" << stats.pool_bytes
                  << " threads=" << opts.num_threads << " seconds=" << seconds << '\n'
                  << mbps << " MB/s  " << mbps / 1000 << " GB/s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
