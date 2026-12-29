#include <kv/store.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct RunDirectory {
    fs::path path;
    explicit RunDirectory(const fs::path& parent)
        : path(parent / ("kv-bench-" + std::to_string(Clock::now().time_since_epoch().count()))) {
        if (!fs::create_directory(path)) throw std::runtime_error("benchmark directory already exists");
    }
    ~RunDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

template<typename F> double elapsed(F operation) {
    const auto start = Clock::now();
    operation();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void report(const char* label, std::size_t bytes, double seconds) {
    const auto rate = static_cast<double>(bytes) / seconds;
    std::cout << label << "  " << rate / 1e6 << " MB/s  " << rate / 1e9 << " GB/s  "
              << seconds * 1000 << " ms\n";
}

void run(std::size_t mib, const fs::path& parent) {
    RunDirectory dir(parent);
    const std::size_t size = mib << 20;
    const auto pages = size / kv::page_size;
    const auto shared = pages * 4 / 5;
    std::mt19937_64 rng(42);
    auto fill = [&](kv::Bytes& bytes, std::size_t offset) {
        for (; offset < bytes.size(); offset += 8) {
            const std::uint64_t word = rng();
            std::memcpy(bytes.data() + offset, &word, 8);
        }
    };
    kv::Bytes a(size);
    fill(a, 0);
    auto b = a;
    fill(b, shared * kv::page_size);
    auto store = kv::Store::open_and_recover(dir.path);
    std::cout << std::fixed << std::setprecision(3) << mib
              << " MiB per checkpoint, direct I/O, logical throughput\n";
    auto write = [&](const char* key, kv::Bytes data) {
        return elapsed([&] { store->put(key, std::move(data)).get(); });
    };
    report("durable put (unique)    ", size, write("a", a));
    report("durable put (80% shared)", size, write("b", b));
    kv::Bytes read;
    const auto seconds = elapsed([&] { read = store->get("b").get(); });
    if (read != b) throw std::runtime_error("readback mismatch");
    report("verified get            ", size, seconds);
    const auto stats = store->stats().get();
    if (stats.unique_pages != 2*pages - shared || stats.data_file_bytes != stats.unique_pages * kv::page_size)
        throw std::runtime_error("unexpected deduplication ratio");
    std::cout << "data " << stats.data_file_bytes << " bytes (" << static_cast<double>(stats.unique_pages) / static_cast<double>(pages)
              << "x one checkpoint), WAL " << stats.wal_bytes << " bytes\n";
    std::array<double, 5> samples;
    for (auto& sample : samples) {
        store.reset();
        sample = elapsed([&] { store = kv::Store::open_and_recover(dir.path); }) * 1000;
        if (store->stats().get().references != 2*pages) throw std::runtime_error("missing references");
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "warm recovery (median of 5) " << samples[2] << " ms\n";
    if (store->get("a").get() != a) throw std::runtime_error("recovery mismatch");
}
} // namespace

int main(int argc, char** argv) {
    std::size_t mib = 64;
    if (argc > 1) {
        std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        auto parsed = std::from_chars(arg.data(), end, mib);
        if (argc > 3 || parsed.ec != std::errc{} || parsed.ptr != end || mib < 1 || mib > 1024) {
            std::cerr << "usage: bench_kv_checkpoint [MiB 1..1024] [existing directory]\n";
            return 2;
        }
    }
    try { run(mib, argc > 2 ? argv[2] : "."); }
    catch (const std::exception& error) {
        std::cerr << "benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
