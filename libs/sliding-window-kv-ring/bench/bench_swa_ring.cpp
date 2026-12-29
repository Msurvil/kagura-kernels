// SPDX-License-Identifier: MIT
#include <swa/ring.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct KV {
    std::uint64_t key;
    std::uint64_t value;
};

using Ring = swa::Ring<KV>;
constexpr std::size_t batch = 32;
constexpr std::size_t draft = 8;
constexpr std::size_t page_size = 16;
constexpr std::size_t sinks = 4;

double elapsed_ns(Clock::time_point start) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
}

template<class F>
double median(F measure) {
    std::array<double, 9> samples{};
    for (auto& sample : samples) {
        sample = measure();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run(std::size_t window, std::uint64_t& checksum) {
    std::vector<Ring> rings;
    rings.reserve(batch);
    for (std::size_t i = 0; i < batch; ++i) {
        auto& ring = rings.emplace_back(swa::Config{sinks, window, page_size, draft});
        for (std::size_t j = 0; j < ring.capacity() + i; ++j) {
            ring.append({j, ~static_cast<std::uint64_t>(j)});
        }
    }

    const auto append = median([&] {
        constexpr std::uint64_t iterations = 1U << 20;
        auto& ring = rings.front();
        const auto base = ring.total_tokens();
        const auto start = Clock::now();
        for (std::uint64_t i = 0; i < iterations; ++i) {
            const auto loc = ring.append({base + i, ~(base + i)});
            checksum += loc.physical_page + loc.slot_offset;
        }
        const auto duration = elapsed_ns(start);
        for (const auto span : ring.spans()) {
            for (const auto& kv : ring.page(span.physical_page).subspan(span.slot_offset, span.count)) {
                checksum += kv.key ^ (kv.value >> 1);
            }
        }
        return duration / iterations;
    });

    // Amortize clock reads across a batch. Stage outside the timed region and
    // advance each ring between batches to exercise different wrap offsets.
    const auto rollback = median([&] {
        constexpr std::size_t repeats = 512;
        double duration = 0;
        for (std::size_t i = 0; i < repeats; ++i) {
            for (auto& ring : rings) {
                ring.append({i, i + 1});
                ring.begin_spec();
                for (std::size_t j = 0; j < draft; ++j) {
                    ring.append_draft({j, i});
                }
            }
            const auto start = Clock::now();
            for (auto& ring : rings) {
                ring.rollback();
            }
            duration += elapsed_ns(start);
            for (const auto& ring : rings) {
                checksum += ring.at(ring.total_tokens() - window).key;
            }
        }
        return duration / (batch * repeats);
    });

    constexpr std::size_t sweep_repeats = 256;
    std::size_t runs = 0;
    const auto sweep = median([&] {
        runs = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < sweep_repeats; ++i) {
            for (const auto& ring : rings) {
                for (const auto span : ring.spans()) {
                    checksum += span.logical_begin ^ (span.physical_page * 31 +
                                                      span.slot_offset + span.count);
                    ++runs;
                }
            }
        }
        return elapsed_ns(start);
    });

    std::cout << std::setw(7) << window << std::setw(14) << append << std::setw(16) << rollback
              << std::setw(14) << sweep / static_cast<double>(runs)
              << std::setw(14) << sweep / (batch * sweep_repeats) << '\n';
}

}  // namespace

int main() {
    std::uint64_t checksum = 0;
    std::cout << " window     append ns     rollback ns       ns/span      ns/sweep\n"
              << std::fixed << std::setprecision(2);
    for (const auto window : {1024U, 4096U, 8192U}) {
        run(window, checksum);
    }
    std::cout << "checksum " << checksum << '\n';
}
