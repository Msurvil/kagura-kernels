#include <expert_io/reader.hpp>
#include "test_file.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace expert_io;
using fixture::mib;

struct Settings {
    std::filesystem::path dir;
    std::uint32_t size_mb = 256;
    std::uint32_t batches = 10;
    bool quick{};
};

std::uint32_t number(std::string_view value) {
    std::uint32_t n{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || n == 0)
        throw std::invalid_argument("expected a positive integer");
    return n;
}

Settings parse(int argc, char* argv[]) {
    Settings s;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--quick") s.quick = true;
        else if (i + 1 == argc) throw std::invalid_argument("unknown option or missing value");
        else if (arg == "--dir") s.dir = argv[++i];
        else if (arg == "--size-mb") s.size_mb = number(argv[++i]);
        else if (arg == "--batches") s.batches = number(argv[++i]);
        else throw std::invalid_argument("unknown option");
    }
    if (s.size_mb < 10) throw std::invalid_argument("--size-mb must be at least 10");
    if (s.dir.empty()) s.dir = std::filesystem::temp_directory_path();
    return s;
}

void run(const std::filesystem::path& path, const Settings& s, Options options) {
    using Clock = std::chrono::steady_clock;
    Reader reader(path, options);
    const auto depth = options.queue_depth;
    const auto file_bytes = static_cast<std::uint64_t>(s.size_mb) * mib;
    std::array<Request, max_depth> requests{};
    const std::span<Request> batch{requests.data(), depth};
    // Same workloads across all splits and backends at each depth.
    std::mt19937_64 random(1031 + depth);
    std::uniform_int_distribution<std::uint32_t> sizes(7, 10);
    std::vector<double> times;
    times.reserve(s.batches);
    std::uint64_t bytes = 0;
    std::uint64_t calls = 0;
    double seconds = 0;

    for (std::uint64_t sample = 0; sample <= s.batches; ++sample) {
        std::uint64_t batch_bytes = 0;
        for (auto& req : batch) {
            req.length = sizes(random) * mib;
            std::uniform_int_distribution<std::uint64_t> slots(0, (file_bytes - req.length) / sector);
            req.offset = slots(random) * sector;
            batch_bytes += req.length;
        }
        const auto start = Clock::now();
        reader.submit(batch);
        const auto results = reader.wait();
        const auto stop = Clock::now();
        for (const auto& result : results) {
            if (result.status != Status::complete)
                throw std::runtime_error(std::string(reader.backend_name()) + " incomplete read, code "
                                         + std::to_string(result.native_error));
        }
        if (sample == 0) continue; // Untimed warmup
        const double elapsed = std::chrono::duration<double>(stop - start).count();
        seconds += elapsed;
        times.push_back(1000.0 * elapsed);
        bytes += batch_bytes;
        calls += reader.io_calls();
    }
    std::sort(times.begin(), times.end());
    const auto percentile = [&](std::uint64_t p) {
        return times[static_cast<std::size_t>((s.batches * p + 99) / 100 - 1)];
    };
    std::cout << std::setw(3) << depth << std::setw(7) << options.split_chunks
              << std::fixed << std::setprecision(3)
              << std::setw(11) << (static_cast<double>(bytes) / seconds / 1e9)
              << std::setw(12) << percentile(50) << std::setw(12) << percentile(99)
              << std::setw(17) << static_cast<double>(calls) / s.batches
              << "   backend = " << reader.backend_name();
    if (reader.fallback_error())
        std::cout << " (HRESULT 0x" << std::hex << reader.fallback_error() << std::dec << ')';
    std::cout << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "bench_ioring_vs_iocp [--dir PATH] [--size-mb 256] [--batches 10] [--quick]\n";
            return 0;
        }
        const auto settings = parse(argc, argv);
        fixture::TestFile file(settings.dir, settings.size_mb);
        std::cout << settings.size_mb << " MiB, random 7-10 MiB reads, "
                  << settings.batches << " measured batches per row\n";
#ifdef _WIN32
        constexpr std::array backends{Backend::io_ring, Backend::iocp};
        std::cout << "* Windows I/O API calls as a syscall proxy (no ETW tracing)\n";
#else
        constexpr std::array backends{Backend::posix};
        std::cout << "* pread calls, including retries\n";
#endif
        std::cout << " QD  split       GB/s      p50 ms      p99 ms  syscalls/batch*\n";
        for (const auto depth : {1u, 4u, 8u, 16u, 32u}) {
            if (settings.quick && depth > 4) break;
            for (const auto split : {1u, 2u, 4u}) {
                for (const auto backend : backends)
                    run(file.path(), settings, {backend, depth, split, 10 * mib});
            }
        }
        file.remove();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
