// SPDX-License-Identifier: MIT
#include <t25/lease_pool.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

using pool = t25::lease_pool<std::uint32_t>;
using clock_type = std::chrono::steady_clock;
constexpr std::size_t iterations = 1'000'000;
constexpr std::size_t batches = 11;
constexpr double target_ns = 25.0;

template<class Key>
std::uint64_t exercise(pool& table, Key key, std::size_t count) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        auto held = table.try_acquire(key);
        if (!held) {
            std::abort();
        }
        sum += held.view()[0];
    }
    return sum;
}

template<class Key>
double measure(const char* label, pool& table, Key key) {
    constexpr std::size_t warmup = 50'000;
    std::array<double, batches> samples{};
    auto checksum = exercise(table, key, warmup);
    for (auto& sample : samples) {
        const auto start = clock_type::now();
        checksum += exercise(table, key, iterations);
        const auto elapsed = clock_type::now() - start;
        sample = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    if (checksum != 17 * (warmup + batches * iterations)) {
        std::abort();
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[batches / 2];
    std::printf("%-8s %8.2f %8.2f %8.2f ns/pair   checksum %llu\n", label,
                samples.front(), median, samples.back(), static_cast<unsigned long long>(checksum));
    return median;
}

} // namespace

int main(int argc, char** argv) {
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (argc > 1 && !check) {
        std::fputs("usage: t25_bench [--check]\n", stderr);
        return EXIT_FAILURE;
    }
    pool table(1);
    auto data = std::make_unique<std::uint32_t[]>(1);
    data[0] = 17;
    const auto id = table.publish(0, std::move(data), 1);
    std::printf("Uncontended acquire + one resident load + release, %zu x %zu pairs\n",
                batches, iterations);
    std::puts("lookup        min   median      max");
    const double stamped = measure("ticket", table, id);
    const double current = measure("index", table, std::size_t{0});
    const bool pass = stamped < target_ns && current < target_ns;
    std::printf("Both medians < %.0f ns: %s\n", target_ns, pass ? "yes" : "no");
    return check && !pass ? EXIT_FAILURE : EXIT_SUCCESS;
}
