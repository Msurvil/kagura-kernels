#include <numa_alloc/portable_aligned_buffer.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <sys/resource.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;
constexpr int passes = 4;

struct Case {
    const char* name;
    numa_alloc::BufferPolicy policy;
    bool prefault;
};

constexpr Case cases[] = {
    {"cold", {}, false},
    {"prefault", {}, true},
    {"large+prefault", {.PreferLargePages = true}, true},
    {"pin", {.LockInRam = true}, false}
};

struct Sample {
    double allocation, preparation, first, write, read;
    long faults;
    bool large, locked, heap;
};

long minor_faults() {
#ifndef _WIN32
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) == 0) {
        return usage.ru_minflt;
    }
#endif
    return -1;
}

Sample measure(const Case& mode, std::size_t count) {
    const auto bytes = count * mib;
    const auto begin = Clock::now();
    numa_alloc::PortableAlignedBuffer buffer(bytes, mode.policy);
    const auto allocated = Clock::now();
    if (mode.prefault) {
        buffer.prefault_pages();
    }
    const auto prepared = Clock::now();

    const auto before = minor_faults();
    const auto first_begin = Clock::now();
    std::memset(buffer.data(), 0x38, bytes);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    const auto first_end = Clock::now();
    const auto after = minor_faults();

    const auto write_begin = Clock::now();
    for (int i = 1; i <= passes; ++i) {
        std::memset(buffer.data(), i, bytes);
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    const auto write_end = Clock::now();
    std::uint64_t sum = 0;
    for (std::size_t offset = 0; offset < bytes; offset += sizeof(std::uint64_t)) {
        std::uint64_t word;
        std::memcpy(&word, buffer.data() + offset, sizeof(word));
        sum += word;
    }
    const auto read_end = Clock::now();
    std::uint64_t expected;
    std::memset(&expected, passes, sizeof(expected));
    if (sum != expected * (bytes / sizeof(expected))) {
        throw std::runtime_error("stream checksum failed");
    }

    const auto latency = [count](Clock::duration elapsed) {
        return std::chrono::duration<double, std::micro>(elapsed).count() / static_cast<double>(count);
    };
    return {latency(allocated - begin), mode.prefault ? latency(prepared - allocated) : 0.0,
            latency(first_end - first_begin), latency(write_end - write_begin) / passes,
            latency(read_end - write_end), before < 0 || after < 0 ? -1 : after - before,
            buffer.is_large_page(), buffer.is_locked(),
            numa_alloc::has_reason(buffer.fallback_reason(), numa_alloc::FallbackReason::MappingFailed)};
}

void report(const Case& mode, std::vector<Sample>& samples) {
    const auto median = [&](auto field) {
        std::sort(samples.begin(), samples.end(), [field](const Sample& a, const Sample& b) {
            return a.*field < b.*field;
        });
        return samples[samples.size() / 2].*field;
    };
    const auto successes = [&](bool Sample::* field) {
        return static_cast<unsigned>(std::count_if(samples.begin(), samples.end(),
            [field](const Sample& s) { return s.*field; }));
    };
    const auto bandwidth = [](double us_per_mib) { return mib / (1000.0 * us_per_mib); };
    const auto first = median(&Sample::first);
    const auto write = median(&Sample::write);
    const auto read = median(&Sample::read);
    const auto allocation = median(&Sample::allocation);
    const auto preparation = median(&Sample::preparation);
    const auto faults = median(&Sample::faults);
    std::printf("%-15s %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8ld %5u %5u %5u\n",
                mode.name, allocation, preparation, first, write, read, bandwidth(first),
                bandwidth(write), bandwidth(read), faults, successes(&Sample::large),
                successes(&Sample::locked), successes(&Sample::heap));
}

std::size_t parse(std::string_view argument) {
    std::size_t value = 0;
    const auto end = argument.data() + argument.size();
    const auto result = std::from_chars(argument.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0) {
        throw std::invalid_argument("expected a positive integer");
    }
    return value;
}
} // namespace

int main(int argc, char** argv) try {
    const auto count = argc > 1 ? parse(argv[1]) : 64;
    const auto trials = argc > 2 ? parse(argv[2]) : 7;
    if (argc > 3 || count > std::numeric_limits<std::size_t>::max() / mib || trials % 2 == 0) {
        throw std::invalid_argument("usage: numa_alloc_bench [MiB] [odd trial count]");
    }
    std::printf("%zu MiB, %zu trials, %zu-byte base pages, %d warm writes per trial\n",
                count, trials, numa_alloc::PortableAlignedBuffer::system_page_size(), passes);
    std::array<std::vector<Sample>, std::size(cases)> results;
    for (std::size_t trial = 0; trial < trials; ++trial) {
        // Rotate the first case to distribute order effects across trials.
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto index = (trial + i) % results.size();
            results[index].push_back(measure(cases[index], count));
        }
    }
    std::puts("Medians in us/MiB and decimal GB/s. Faults are first-write minor faults (-1 if unavailable).");
    std::puts("Large, lock and heap count trials with each achieved capability or storage path.");
    std::puts("case            alloc-us  prep-us first-us write-us  read-us first-GB write-GB  read-GB   faults large  lock  heap");
    for (std::size_t i = 0; i < results.size(); ++i) {
        report(cases[i], results[i]);
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return 1;
}
