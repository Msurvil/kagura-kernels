// SPDX-License-Identifier: MIT
#include "file.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {
using namespace nvme;
using namespace support;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
using Microseconds = std::chrono::duration<double, std::micro>;

constexpr std::size_t rounds = 32;
constexpr std::size_t burst = 4;
constexpr std::size_t demand_bytes = 64 * KiB;

struct Workload {
    std::uint64_t size;
    std::size_t background;
    explicit Workload(std::uint64_t bytes)
        : size(bytes), background(static_cast<std::size_t>(std::min<std::uint64_t>(bytes, 8 * MiB))) {}

    std::uint64_t prefetch(std::size_t round) const {
        return round % (size / background) * background;
    }
    std::uint64_t demand(std::size_t sample) const {
        return ((sample * 997 + 17) % (size / demand_bytes)) * demand_bytes;
    }
};

struct Metrics {
    std::array<double, rounds * burst> demand_ms{};
    double gbps{};

    void finish(Clock::time_point start, const Workload& load) {
        const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
        gbps = static_cast<double>(rounds * (load.background + burst * demand_bytes)) / seconds / 1e9;
        std::sort(demand_ms.begin(), demand_ms.end());
    }

    void print(const char* name, double cancel_us = -1, double drain_us = -1) const {
        auto percentile = [&](std::size_t p) { return demand_ms[(p * demand_ms.size() + 99) / 100 - 1]; };
        std::cout << std::left << std::setw(26) << name << std::right << std::fixed
                  << std::setprecision(3) << std::setw(12) << percentile(50)
                  << std::setw(12) << percentile(99) << std::setw(12) << gbps;
        if (cancel_us < 0) std::cout << std::setw(14) << "n/a" << std::setw(14) << "n/a";
        else std::cout << std::setw(14) << cancel_us << std::setw(14) << drain_us;
        std::cout << std::endl;
    }
};

void sync_run(const char* path, const Workload& load) {
    DirectFile file(path, false);
    AlignedBuffer fg(burst * demand_bytes), bg(load.background);
    Metrics stats;
    const auto start = Clock::now();
    for (std::size_t round = 0; round < rounds; ++round) {
        // All five requests arrive together. One blocking queue serves them FIFO.
        const auto arrival = Clock::now();
        file.read(load.prefetch(round), bg.span());
        for (std::size_t i = 0; i < burst; ++i) {
            const auto sample = round * burst + i;
            file.read(load.demand(sample), fg.span().subspan(i * demand_bytes, demand_bytes));
            stats.demand_ms[sample] = Milliseconds(Clock::now() - arrival).count();
        }
    }
    stats.finish(start, load);
    stats.print("Single-Queue Sync");
}

struct Probe final : Handler {
    Clock::time_point completed{};
    Result result{};
    Reader* cancel_on_first = nullptr;
    Clock::time_point cancel_start{};
    double cancel_us{};

    void on_chunk(std::uint64_t, std::uint32_t, std::uint64_t, std::uint32_t,
                  std::byte*) noexcept override {
        if (cancel_on_first) {
            cancel_start = Clock::now();
            cancel_on_first->cancel_prefetch();
            cancel_us = Microseconds(Clock::now() - cancel_start).count();
            cancel_on_first = nullptr;
        }
    }

    void on_done(std::uint64_t, Result r) noexcept override {
        completed = Clock::now();
        result = r;
    }

    void verify(std::size_t bytes) const {
        if (result.status != Status::success || result.bytes != bytes)
            throw std::runtime_error("streaming read failed, native error " +
                                     std::to_string(result.native_error));
    }
};

void dual_run(const char* path, const Workload& load, Backend backend, const char* label) {
    AlignedBuffer fg(burst * demand_bytes), bg(load.background);
    std::array<Probe, burst> demand;
    Probe prefetch;
    Options options;
    options.backend = backend;
    Reader reader(path, fg.span(), bg.span(), options);
    if (reader.backend() != backend) {
        std::cout << label << " unavailable (fell back to IOCP)\n";
        return;
    }

    auto start_prefetch = [&](std::size_t round) {
        const Request request{round, load.prefetch(round), bg.span(), &prefetch,
                              reader.prefetch_generation()};
        if (reader.submit(Lane::Prefetch, request) != Submit::accepted)
            throw std::runtime_error("prefetch rejected");
    };

    Metrics stats;
    const auto start = Clock::now();
    for (std::size_t round = 0; round < rounds; ++round) {
        const auto arrival = Clock::now();
        start_prefetch(round);
        for (std::size_t i = 0; i < burst; ++i) {
            const auto sample = round * burst + i;
            auto part = fg.span().subspan(i * demand_bytes, demand_bytes);
            const Request request{sample, load.demand(sample), part, &demand[i]};
            if (reader.submit(Lane::Demand, request) != Submit::accepted)
                throw std::runtime_error("demand rejected");
        }
        reader.wait_idle(Lane::Demand);
        reader.wait_idle(Lane::Prefetch);
        prefetch.verify(load.background);
        for (std::size_t i = 0; i < burst; ++i) {
            demand[i].verify(demand_bytes);
            stats.demand_ms[round * burst + i] = Milliseconds(demand[i].completed - arrival).count();
        }
    }
    stats.finish(start, load);

    // Keep cancelled bytes out of the equal-work comparison. Trigger each
    // cancellation at the first callback, when the remaining reads are live.
    double cancel_us = 0, drain_us = 0;
    constexpr std::size_t trials = 8;
    for (std::size_t i = 0; i < trials; ++i) {
        prefetch.cancel_on_first = &reader;
        start_prefetch(i);
        reader.wait_idle(Lane::Prefetch);
        if (prefetch.result.status != Status::cancelled || prefetch.result.bytes != options.chunk_size)
            throw std::runtime_error("expected cancellation after the first chunk");
        cancel_us += prefetch.cancel_us;
        drain_us += Microseconds(prefetch.completed - prefetch.cancel_start).count();
    }
    stats.print(label, cancel_us / trials, drain_us / trials);
}
} // namespace

int main(int argc, char** argv) try {
    auto directory = std::filesystem::temp_directory_path();
    std::uint64_t size_mb = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--dir" && i + 1 < argc) directory = argv[++i];
        else if (option == "--size-mb" && i + 1 < argc) {
            const std::string_view v = argv[++i];
            const auto end = v.data() + v.size();
            const auto parsed = std::from_chars(v.data(), end, size_mb);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !size_mb || size_mb > INT64_MAX / MiB)
                throw std::invalid_argument("expected a positive --size-mb value");
        } else {
            std::cerr << "Usage: bench_dual_lane_nvme [--size-mb N] [--dir PATH]\n";
            return option == "--help" ? 0 : 2;
        }
    }
    const Workload load(size_mb * MiB);
    TemporaryFile file(directory, load.size);
    std::cout << "Direct I/O, " << size_mb << " MiB file in " << directory.string()
              << ", " << rounds << " bursts of " << load.background / MiB
              << " MiB prefetch + " << burst << " x 64 KiB demand\n"
              << "Backend                     P50 ms      P99 ms        GB/s     cancel us      drain us\n";
    sync_run(file.path(), load);
#ifdef _WIN32
    dual_run(file.path(), load, Backend::IOCP, "Dual-Lane IOCP");
    dual_run(file.path(), load, Backend::IoRing, "Dual-Lane IoRing");
#else
    dual_run(file.path(), load, Backend::PosixFallback, "Dual-Lane POSIX");
    std::cout << "IOCP and IoRing require Windows.\n";
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
