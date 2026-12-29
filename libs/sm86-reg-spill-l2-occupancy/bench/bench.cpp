// SPDX-License-Identifier: MIT
#include <smocc/ptxas.hpp>
#include <smocc/table.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <streambuf>
#include <vector>

namespace {
using namespace smocc;

// Count serialized bytes without copying them to disk or storing the table.
struct Sink : std::streambuf {
    std::uint64_t bytes{};
    std::streamsize xsputn(const char*, std::streamsize n) override {
        bytes += static_cast<std::uint64_t>(n);
        return n;
    }
    int_type overflow(int_type c) override {
        if (c != traits_type::eof()) ++bytes;
        return traits_type::not_eof(c);
    }
};

template<class Work>
void measure(std::string_view label, std::size_t rows, Work work) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 9> timings{};
    const auto reference = work();
    for (auto& ns : timings) {
        const auto start = Clock::now();
        const auto checksum = work();
        const auto stop = Clock::now();
        if (!reference || checksum != reference) {
            std::cerr << "Unstable checksum for " << label << '\n';
            std::exit(1);
        }
        ns = std::chrono::duration<double, std::nano>(stop - start).count() / static_cast<double>(rows);
    }
    std::sort(timings.begin(), timings.end());
    const double median = timings[timings.size() / 2];
    std::cout << label << ',' << rows << ',' << std::fixed << std::setprecision(2)
              << median << ',' << 1e9 / median << ',' << reference << '\n';
}
} // namespace

int main() {
    constexpr std::string_view report =
        "ptxas info    : Compiling entry function 'tile' for 'sm_120'\n"
        "ptxas info    : Function properties for tile\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 48 registers, used 1 barriers, 8192 bytes smem\n";
    std::mt19937_64 rng(86);
    std::vector<Row> inputs;
    constexpr Arch targets[]{Arch::sm_86, Arch::sm_89, Arch::sm_120};
    for (unsigned i = 0; i < 4096; ++i) {
        Kernel k{1 + static_cast<unsigned>(rng() % 128), 1 + static_cast<unsigned>(rng() % 512),
                 rng() % 32768, 0, rng() % 100000000, rng() % 10000000, rng() % 20000000000ULL};
        k.stride_words = static_cast<unsigned>(rng() % 65);
        inputs.push_back({"tile", k, preset(targets[i % 3])});
    }
    std::cout << "operation,rows_per_sample,median_ns_per_row,rows_per_s,checksum\n";
    measure("solve", 256 * inputs.size(), [&] {
        std::uint64_t checksum = 0;
        for (unsigned n = 0; n < 256; ++n) {
            for (const auto& row : inputs) {
                const auto a = solve(row.kernel, row.device);
                checksum += a.active_warps_per_sm + a.banking.conflict_degree +
                            static_cast<unsigned>(a.sol_pct * 100) + a.l2_excess_bytes;
            }
        }
        return checksum;
    });
    measure("parse", 100000, [&] {
        std::uint64_t checksum = 0;
        for (unsigned i = 0; i < 100000; ++i) {
            PtxasParser p(report);
            Entry e;
            if (p.next(e) != ParseCode::entry) return std::uint64_t{0};
            checksum += e.kernel.registers_per_thread + e.kernel.smem_bytes;
            if (p.next(e) != ParseCode::end) return std::uint64_t{0};
        }
        return checksum;
    });
    for (Format format : {Format::json, Format::csv}) {
        measure(format == Format::json ? "solve+json" : "solve+csv", inputs.size(), [&] {
            Sink sink;
            std::ostream out(&sink);
            const auto result = write_table(out, inputs, format);
            return result.invalid || !out ? std::uint64_t{0} : sink.bytes;
        });
    }
}
