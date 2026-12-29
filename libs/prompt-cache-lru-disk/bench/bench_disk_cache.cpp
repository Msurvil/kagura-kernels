// SPDX-License-Identifier: MIT
#include <prompt_cache/disk_cache.hpp>

#include "../support/temp_directory.hpp"

#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace prompt_cache;

void require(bool condition) {
    if (!condition) {
        throw std::runtime_error("benchmark operation failed");
    }
}

template<class Operation>
void measure(std::string_view name, std::size_t kib, std::size_t count,
             std::size_t bytes_per_operation, Operation run) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        run(i);
    }
    const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
    const auto us = elapsed.count() / static_cast<double>(count);
    std::cout << std::setw(6) << kib << std::setw(20) << name << std::setw(10) << count
              << std::fixed << std::setprecision(3) << std::setw(14) << us
              << std::setw(14) << static_cast<double>(bytes_per_operation) / us << '\n';
}

void benchmark(std::size_t kib) {
    constexpr std::size_t entries = 16;
    const auto bytes = kib * 1024;
    const auto count = 32 * 1024 / kib; // 32 MiB per timed put or hit loop
    TempDirectory dir;
    DiskCache cache(dir.path(), 7, entries * (bytes + DiskCache::header_bytes));
    std::mt19937 random(314159);
    std::vector<std::byte> data(bytes), out;
    for (auto& value : data) {
        value = static_cast<std::byte>(random() & 255u);
    }
    const auto key = [](std::size_t i) -> Key128 { return {i % entries, 1}; };
    for (std::size_t i = 0; i < entries; ++i) {
        require(cache.put(key(i), data) == ErrorCode::ok);
    }

    measure("put", kib, count, bytes, [&](auto i) {
        require(cache.put(key(i), data) == ErrorCode::ok);
    });
    measure("get hit", kib, count, bytes, [&](auto i) {
        require(cache.get(key(i), out) == ErrorCode::ok);
    });
    require(out == data);
    measure("get miss", kib, 500'000, 0, [&](auto i) {
        require(cache.get({i + entries, 1}, out) == ErrorCode::miss);
    });
    measure("recover_directory", kib, 4, entries * bytes, [&](auto) {
        require(cache.recover_directory() == ErrorCode::ok && cache.size() == entries);
    });
}
} // namespace

int main() {
    try {
        std::cout << "   KiB           operation       ops         us/op          MB/s\n";
        for (const auto kib : {64u, 256u, 1024u}) {
            benchmark(kib);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
