#include "wal/wal.hpp"
#include "../support/temp_dir.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;
constexpr wal::Options options{16 * 1024 * 1024};
constexpr std::size_t scan_passes = 3;

template<class F>
double seconds(F operation) {
    const auto start = Clock::now();
    operation();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void measure_append(const std::filesystem::path& dir, const std::string& payload,
                    std::size_t count, bool per_record) {
    auto log = wal::Wal::open_and_recover(dir, options);
    const double elapsed = seconds([&] {
        for (std::size_t n = 0; n < count; ++n) {
            log.append(payload);
            if (per_record) {
                log.sync();
            }
        }
        if (!per_record) {
            log.sync();
        }
    });
    if (log.last_lsn() != count) {
        throw std::runtime_error("append count mismatch");
    }
    const double rate = static_cast<double>(count) / elapsed;
    std::cout << (per_record ? "  fsync/record   " : "  buffered       ")
              << rate / 1e3 << " K records/s   "
              << rate * static_cast<double>(payload.size()) / 1e6 << " MB/s\n";
}

void measure(std::size_t payload_size) {
    TempDir tmp;
    const auto dir = tmp.path / "buffered";
    const std::string payload(payload_size, 'w');
    const std::size_t count = 64 * 1024 * 1024 / payload_size;
    constexpr std::size_t sync_count = 1000;
    std::cout << payload_size << " B payload (" << count << " buffered, "
              << sync_count << " fsynced)\n";
    measure_append(dir, payload, count, false);
    measure_append(tmp.path / "synced", payload, sync_count, true);

    const double gigabytes = static_cast<double>(payload_size * count * scan_passes) / 1e9;
    const auto recovery = seconds([&] {
        for (std::size_t pass = 0; pass < scan_passes; ++pass) {
            auto log = wal::Wal::open_and_recover(dir, options);
            if (log.last_lsn() != count || log.discarded_tail_bytes() != 0) {
                throw std::runtime_error("recovery mismatch");
            }
        }
    });
    auto log = wal::Wal::open_and_recover(dir, options);
    const auto replay = seconds([&] {
        for (std::size_t pass = 0; pass < scan_passes; ++pass) {
            std::size_t seen = 0;
            log.replay(1, [&](const wal::Record& record) {
                if (record.lsn != ++seen || record.payload.size() != payload_size) {
                    throw std::runtime_error("replay mismatch");
                }
            });
            if (seen != count) {
                throw std::runtime_error("incomplete replay");
            }
        }
    });
    std::cout << "  recovery       " << gigabytes / recovery << " GB/s\n"
              << "  replay         " << gigabytes / replay << " GB/s\n";
}
}  // namespace

int main() {
    try {
        std::cout << std::fixed << std::setprecision(2);
        measure(128);
        measure(4096);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
