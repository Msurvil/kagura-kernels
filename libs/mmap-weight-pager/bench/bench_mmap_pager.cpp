// SPDX-License-Identifier: MIT
#include <mmap_pager/mapped_file.hpp>
#include "temp_file.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace mmap_pager;
using Clock = std::chrono::steady_clock;
constexpr std::size_t kib = 1024;
constexpr std::size_t mib = 1024 * kib;
constexpr std::size_t file_bytes = 64 * mib;
constexpr std::size_t samples = 9;
constexpr std::size_t passes = 4;
constexpr std::size_t remaps = 1024;

template<class T>
T require(Result<T> result) {
    if (!result) throw std::runtime_error("Pager operation failed");
    return std::move(result).value();
}

template<class Operation>
double median_seconds(Operation operation) {
    std::array<double, samples> times{};
    for (auto& elapsed : times) {
        const auto start = Clock::now();
        operation();
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

// Each block is a multiple of eight bytes. Load all words without aliasing the file as integers.
std::uint64_t read_pass(const MappedFile& file, const std::vector<std::size_t>& order,
                        std::size_t block) {
    std::uint64_t checksum = 0;
    for (const auto index : order) {
        const auto bytes = require(file.slice(index * block, block));
        for (std::size_t i = 0; i < bytes.size(); i += sizeof(std::uint64_t)) {
            std::uint64_t word;
            std::memcpy(&word, bytes.data() + i, sizeof(word));
            checksum += word;
        }
    }
    return checksum;
}

void bandwidth(const MappedFile& file, std::size_t block, std::uint64_t expected) {
    std::vector<std::size_t> order(file_bytes / block);
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (const bool random : {false, true}) {
        if (random) std::shuffle(order.begin(), order.end(), std::mt19937{42});
        const auto seconds = median_seconds([&] {
            for (std::size_t i = 0; i < passes; ++i) {
                if (read_pass(file, order, block) != expected) {
                    throw std::runtime_error("Read checksum mismatch");
                }
            }
        });
        std::cout << (random ? "random     " : "sequential ") << block / kib << " KiB  "
                  << static_cast<double>(file_bytes * passes) / seconds / 1e9 << " GB/s\n";
    }
}

void remap_latency(const MappedFile& file, std::size_t block) {
    auto window = require(file.map_window(0, block));
    const auto seconds = median_seconds([&] {
        for (std::size_t i = 0; i < remaps; ++i) {
            // Slide by 4 KiB with an unaligned start. Do not fault in pages here.
            const auto offset = i * 4 * kib + 17;
            if (file.remap(window, offset, block) != ErrorCode::ok) {
                throw std::runtime_error("Remap failed");
            }
        }
    });
    std::cout << "remap      " << block / kib << " KiB  " << seconds * 1e6 / remaps << " us\n";
}
} // namespace

int main() {
    try {
        test_support::TempFile fixture(file_bytes);
        std::cout << std::fixed << std::setprecision(3)
                  << "64 MiB fixture, median of " << samples << " batches, granularity "
                  << allocation_granularity() << " bytes\n";
        {
            auto file = require(MappedFile::open(fixture.path()));
            const auto expected = read_pass(file, {0}, file_bytes);
            std::cout << "Warm reads, " << passes << " passes per batch, checksum " << expected << '\n';
            bandwidth(file, 4 * kib, expected);
            bandwidth(file, 2 * mib, expected);
        }
        auto file = require(MappedFile::open(fixture.path(), MapMode::windowed));
        std::cout << "Map + unmap, " << remaps << " replacements per batch\n";
        remap_latency(file, 4 * kib);
        remap_latency(file, 2 * mib);
    } catch (const std::exception&) {
        std::cerr << "Benchmark failed during fixture creation, mapping or read verification\n";
        return 1;
    }
}
