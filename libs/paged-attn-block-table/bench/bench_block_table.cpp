// SPDX-License-Identifier: MIT
#include "paged_attn/block_table.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace {

using namespace paged_attn;

void require(bool ok) {
    if (!ok) {
        std::cerr << "Unexpected benchmark state\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class Run, class Reset>
double median_ns(std::size_t operations, Run run, Reset reset) {
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i < 10; ++i) {
        run();
        reset();
    }
    std::array<double, 501> samples{};
    for (auto& sample : samples) {
        const auto start = Clock::now();
        run();
        const auto elapsed = Clock::now() - start;
        reset();
        sample = std::chrono::duration<double, std::nano>(elapsed).count()
                 / static_cast<double>(operations);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark(SeqId active) {
    constexpr std::uint32_t width = 32;
    constexpr std::uint32_t block_size = 16;
    constexpr TokenCount initial = width * block_size;
    BlockTable table({16'384, block_size, 2 * active});
    std::vector<SeqId> batch(active);
    std::iota(batch.begin(), batch.end(), SeqId{0});
    for (SeqId id : batch) {
        require(table.create_seq(id) == Status::ok);
        require(table.append_tokens(id, initial).status == Status::ok);
    }

    // Decode one token per sequence per step, allocating every 16th step.
    constexpr unsigned steps = 64;
    const double append = median_ns(active * steps, [&] {
        for (unsigned step = 0; step < steps; ++step) {
            for (SeqId id : batch) {
                require(table.append_tokens(id, 1).status == Status::ok);
            }
        }
    }, [&] {
        for (SeqId id : batch) {
            require(table.truncate_seq(id, initial) == Status::ok);
        }
    });

    // One temporary child for each active parent, with warmed row storage.
    const double fork = median_ns(active, [&] {
        for (SeqId id : batch) {
            require(table.fork_seq(id, active + id) == Status::ok);
        }
    }, [&] {
        for (SeqId id : batch) {
            require(table.free_seq(active + id) == Status::ok);
        }
    });

    std::vector<BlockId> matrix(active * width);
    constexpr unsigned exports = 32;
    const double emit = median_ns(exports, [&] {
        for (unsigned i = 0; i < exports; ++i) {
            require(table.export_block_table_matrix(batch, width, matrix) == Status::ok);
        }
    }, [] {});
    require(matrix.front() == 0 && matrix.back() == static_cast<BlockId>(matrix.size() - 1));
    require(table.verify_invariants());
    std::cout << std::setw(8) << active << std::setw(17) << append << std::setw(12) << fork
              << std::setw(28) << emit << '\n';
}

} // namespace

int main() {
    std::cout << "Median ns/op, 16384 blocks, 16 tokens/block, 32 blocks/parent\n"
              << "  active    append_tokens    fork_seq   export_block_table_matrix\n"
              << std::fixed << std::setprecision(2);
    for (SeqId active : {64U, 128U, 256U}) {
        benchmark(active);
    }
}
