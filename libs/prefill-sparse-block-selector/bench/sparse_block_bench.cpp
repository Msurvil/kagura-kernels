#include "prefill/selector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using prefill::Backend;
using prefill::Score;
using prefill::Selector;
constexpr std::size_t dimensions = 128;
constexpr std::size_t block_size = 64;
constexpr std::size_t top_k = 32;
constexpr std::size_t sinks = 1;
constexpr std::size_t local = 4;
constexpr std::size_t max_tokens = 128 * 1024;
using Row = std::array<float, dimensions>;
using Queries = std::array<Row, 32>;
using Top = std::array<std::size_t, top_k>;

struct Random {
    std::uint32_t state = 0x15ac720bu;

    float value() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return (static_cast<int>(state >> 16) - 32768) / 32768.0f;
    }

    Row row() {
        Row result{};
        for (auto& x : result) {
            x = value();
        }
        return result;
    }
};

// Softmax preserves token order. Rank a block by its highest dense logit.
Top dense_top(std::span<const Row> keys, const Row& q) {
    std::vector<std::pair<double, std::size_t>> ranks;
    for (std::size_t id = sinks; id < keys.size() / block_size - local; ++id) {
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t t = id * block_size; t < (id + 1) * block_size; ++t) {
            double dot = 0;
            for (std::size_t d = 0; d < dimensions; ++d) {
                dot += static_cast<double>(q[d]) * keys[t][d];
            }
            best = std::max(best, dot);
        }
        ranks.emplace_back(-best, id);
    }
    std::partial_sort(ranks.begin(), ranks.begin() + top_k, ranks.end());
    Top result{};
    for (std::size_t i = 0; i < top_k; ++i) {
        result[i] = ranks[i].second;
    }
    return result;
}

double recall(Selector& index, const Queries& queries, const std::array<Top, 32>& dense,
              Score mode) {
    std::size_t hits = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto ids = index.select_blocks(index.token_count(), queries[i], top_k, sinks,
                                             local, mode, Backend::scalar);
        if (ids.size() != sinks + top_k + local) {
            throw std::runtime_error("unexpected number of selected blocks");
        }
        std::array<std::size_t, sinks + top_k + local> saved{};
        std::copy(ids.begin(), ids.end(), saved.begin());
        if (prefill::avx2_available()) {
            const auto fast = index.select_blocks(index.token_count(), queries[i], top_k, sinks,
                                                  local, mode, Backend::avx2);
            if (!std::ranges::equal(saved, fast)) {
                throw std::runtime_error("backend mismatch");
            }
        }
        for (const auto id : dense[i]) {
            hits += std::binary_search(saved.begin(), saved.end(), id);
        }
    }
    return 100.0 * static_cast<double>(hits) / (queries.size() * top_k);
}

double latency(Selector& index, const Queries& queries, Score mode, Backend backend,
               std::uint64_t& checksum) {
    const auto repetitions = max_tokens / index.token_count();
    std::array<double, 9> samples{};
    // One warm-up batch followed by nine timed batches.
    for (std::size_t batch = 0; batch <= samples.size(); ++batch) {
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t rep = 0; rep < repetitions; ++rep) {
            for (const auto& q : queries) {
                const auto ids = index.select_blocks(index.token_count(), q, top_k, sinks,
                                                     local, mode, backend);
                checksum += ids[sinks + top_k / 2];
            }
        }
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        if (batch != 0) {
            const auto us = std::chrono::duration<double, std::micro>(elapsed).count();
            samples[batch - 1] = us / static_cast<double>(repetitions * queries.size());
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main() {
    Random random;
    Queries queries{};
    for (auto& q : queries) {
        q = random.row();
    }
    std::vector<Row> keys(max_tokens);
    for (std::size_t i = 0; i < max_tokens; i += block_size) {
        const auto center = random.row();
        for (auto& key : std::span(keys).subspan(i, block_size)) {
            for (std::size_t d = 0; d < dimensions; ++d) {
                key[d] = center[d] + random.value();
            }
        }
    }

    Selector index(dimensions, block_size, max_tokens);
    std::uint64_t checksum = 0;
    std::puts("D=128 B=64 K=32 sinks=1 local=4 queries=32 FP64");
    std::puts(" ctx    score     scalar_us    avx2_us   speedup    avx2_q/s   recall@32");
    for (std::size_t tokens : {8192, 32768, 65536, 131072}) {
        while (index.token_count() < tokens) {
            index.append(keys[index.token_count()]);
        }
        std::array<Top, 32> dense{};
        for (std::size_t i = 0; i < queries.size(); ++i) {
            dense[i] = dense_top(std::span(keys).first(tokens), queries[i]);
        }
        for (auto mode : {Score::upper, Score::centroid}) {
            const auto percent = recall(index, queries, dense, mode);
            const auto scalar = latency(index, queries, mode, Backend::scalar, checksum);
            std::printf("%4zuK   %-9s %9.2f", tokens / 1024,
                        mode == Score::upper ? "upper" : "centroid", scalar);
            if (prefill::avx2_available()) {
                const auto avx2 = latency(index, queries, mode, Backend::avx2, checksum);
                std::printf("  %9.2f   %6.2fx  %10.0f", avx2, scalar / avx2, 1e6 / avx2);
            } else {
                std::printf("        n/a       n/a         n/a");
            }
            std::printf("     %6.2f%%\n", percent);
        }
    }
    std::printf("checksum=%llu\n", static_cast<unsigned long long>(checksum));
}
