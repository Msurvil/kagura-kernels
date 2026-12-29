#include "synthetic.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

int main() try {
    using Clock = std::chrono::steady_clock;
    fixture::TempDir dir;
    fixture::make_set(dir.path, 4, false, 8, 4096, 2048);
    const gsv::Options options{true};

    // Prime the file cache and establish expected digests outside the timed region.
    const auto baseline = gsv::verify(dir.path, options);
    std::ostringstream expected;
    gsv::write_manifest(expected, baseline);
    std::uint64_t size = 0;
    std::size_t tensors = 0;
    for (const auto& shard : baseline.archive.shards) {
        size += shard.file_bytes;
        tensors += shard.tensors.size();
    }
    constexpr int iterations = 100;
    const auto begin = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        const auto archive = gsv::inspect(dir.path, options);
        if (archive.shards.size() != baseline.archive.shards.size()) {
            throw std::runtime_error("unexpected shard count");
        }
    }
    const double parse_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count()
                          / iterations;
    std::array<double, 3> seconds;
    for (double& elapsed : seconds) {
        std::istringstream manifest(expected.str());
        const auto start = Clock::now();
        const auto report = gsv::verify(dir.path, options);
        gsv::check_manifest(manifest, report);
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(seconds.begin(), seconds.end());
    const auto bytes = static_cast<double>(size);
    std::cout << std::fixed << std::setprecision(3)
              << "shards=" << baseline.archive.shards.size() << " tensors=" << tensors
              << " bytes=" << size << " MiB=" << bytes / 1048576.0
              << "\nmetadata_parse_us=" << parse_us << " (mean of " << iterations << ")"
              << "\nverify_seconds=" << seconds[1] << " GB/s=" << bytes / seconds[1] / 1e9
              << " (median of " << seconds.size() << ", warm cache)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
