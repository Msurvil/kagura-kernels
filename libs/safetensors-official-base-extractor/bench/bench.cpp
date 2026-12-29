#include <base_extractor/extractor.hpp>
#include <base_extractor/sha256.hpp>

#include "../tests/support.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    using namespace base_extractor;
    try {
        unsigned mib = 128;
        if (argc == 2) {
            const std::string_view arg(argv[1]);
            const auto end = arg.data() + arg.size();
            const auto result = std::from_chars(arg.data(), end, mib);
            if (result.ec != std::errc{} || result.ptr != end) mib = 0;
        }
        if (argc > 2 || !mib || mib > 16384) {
            throw std::invalid_argument("usage: bench_base_extractor [1..16384 MiB per retained tensor]");
        }
        fixture::Temp tmp;
        const auto src = tmp.root / "src", dst = tmp.root / "out";
        fixture::large_model(src, mib * 1024ULL * 1024);
        Options options;
        options.include.globs = {"table", "dense"};
        const auto start = std::chrono::steady_clock::now();
        const auto result = extract(src, dst, options);
        const auto written = std::chrono::steady_clock::now();
        const auto verified = verify(dst);
        const std::chrono::duration<double> elapsed = written - start;
        const std::chrono::duration<double> check_time = std::chrono::steady_clock::now() - written;
        const double megabytes = static_cast<double>(result.payload_bytes) / 1e6;
        if (result.copied != 1 || result.repacked != 1 || result.payload_bytes != mib * 2097152ULL ||
            verified.verified != 2) throw std::runtime_error("unexpected benchmark output");
        std::cout << std::fixed << std::setprecision(2)
                  << "sequential streaming (copy + repack, tensor + shard SHA-256, atomic writes)\n"
                  << "payload_bytes=" << result.payload_bytes << " seconds=" << elapsed.count()
                  << " throughput=" << megabytes / elapsed.count()
                  << " MB/s verification=" << megabytes / check_time.count()
                  << " MB/s peak_buffer_bytes=" << result.peak_buffer_bytes
                  << " sha256=" << (Sha256::accelerated() ? "SHA-NI" : "portable") << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
