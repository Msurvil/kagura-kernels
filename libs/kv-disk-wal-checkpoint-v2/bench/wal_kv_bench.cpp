#include "kvwal/hash.hpp"
#include "kvwal/store.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
using namespace kvwal;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

constexpr std::uint32_t sessions = 128;
constexpr std::uint32_t page_size = 16 * 1024;
constexpr std::uint32_t per_session = 128;
constexpr std::uint32_t prefix = 48;
constexpr std::uint32_t unique = prefix + (per_session - prefix) * sessions;
constexpr std::uint32_t logical = sessions * per_session;

class WorkDir {
public:
    const fs::path path;
    explicit WorkDir(const fs::path& parent)
        : path(parent / ("kvwal-bench-" + std::to_string(Clock::now().time_since_epoch().count()))) {
        if (!fs::create_directory(path)) throw std::runtime_error("cannot create benchmark directory");
    }
    ~WorkDir() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void fill(std::span<std::byte> page, std::uint64_t id) {
    auto x = (id + 1) * 0xbb437bf1dff697c9ULL;
    for (auto& b : page) {
        x ^= x << 9;
        x ^= x >> 13;
        x ^= x << 19;
        b = static_cast<std::byte>(x & 255);
    }
}

int run(const fs::path& parent) {
    WorkDir dir(parent);
    Options opt{page_size, logical, 0};
    opt.disk_bytes = opt.bytes_for(logical);
    std::vector<std::byte> batch(per_session * page_size);
    auto block = [&](std::uint32_t i) {
        return std::span{batch}.subspan(i * page_size, page_size);
    };
    for (std::uint32_t i = 0; i < prefix; ++i) fill(block(i), i);

    Seconds writes{};
    Stats saved{};
    {
        auto disk = open_directory(dir.path);
        Store store(*disk, opt);
        for (std::uint32_t s = 0; s < sessions; ++s) {
            for (auto i = prefix; i < per_session; ++i)
                fill(block(i), i + s * (per_session - prefix));
            const auto begin = Clock::now();
            if (!store.checkpoint(s, batch)) throw std::runtime_error("capacity exhausted");
            writes += Clock::now() - begin;
        }
        saved = store.stats();
        if (saved.resident != unique || saved.links != logical)
            throw std::runtime_error("unexpected deduplication result");
        const auto tail = encode({Op::LinkPrefix, saved.last_lsn + 1, sessions, 0});
        disk->write(File::wal, saved.wal_bytes, std::span{tail}.first<17>());
        disk->sync(File::wal);
    }

    const auto start = Clock::now();
    auto disk = open_directory(dir.path);
    Store recovered(*disk, opt);
    const Seconds elapsed = Clock::now() - start;
    const auto stats = recovered.stats();
    if (stats.links != logical || stats.resident != unique || stats.sessions != sessions ||
        stats.wal_bytes != saved.wal_bytes || recovered.references(0, 0) != sessions)
        throw std::runtime_error("incomplete recovery");
    std::vector<std::byte> page(page_size);
    for (std::uint32_t i = 0; i < per_session; ++i) {
        if (!recovered.read(sessions - 1, i, page) ||
            !std::equal(page.begin(), page.end(), block(i).begin()))
            throw std::runtime_error("wrong page contents");
    }
    const double mb = double(stats.links) * page_size / 1e6;
    const double saved_pct = 100.0 * (1.0 - double(stats.resident) / stats.links);
    std::printf("hash=%s sessions=%u page_bytes=%u shared_pages_per_session=%u\n"
                "committed_pages=%u unique_pages=%u wal_bytes=%llu\n"
                "checkpoint_MB_s=%.2f dedup_savings_pct=%.2f recovery_ms=%.2f\n",
                avx2_enabled() ? "AVX2" : "scalar", sessions, page_size, prefix, stats.links,
                stats.resident, static_cast<unsigned long long>(saved.wal_bytes),
                mb / writes.count(), saved_pct, elapsed.count() * 1000);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: wal_kv_bench [parent-directory]");
        return run(argc == 2 ? std::filesystem::path(argv[1]) : std::filesystem::current_path());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
