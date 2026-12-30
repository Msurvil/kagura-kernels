#include "think_loop/loop_guard.hpp"
#include "../fixtures/structured.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using think_loop::LoopGuard;
using think_loop::TokenId;

constexpr std::size_t count = 1'000'000;
constexpr std::size_t block_size = 1'000;
constexpr std::array<unsigned, 4> periods{0, 1, 5, 64};

struct Scores {
    unsigned expected{};
    unsigned correct{};
    unsigned unexpected{};
};

std::vector<TokenId> make_stream() {
    // Each positive block ends at the first possible detection. Random
    // context and loop motifs use separate vocabularies.
    std::vector<TokenId> tokens(count);
    std::uint32_t seed = 1234567;
    TokenId prior = 0;
    for (std::size_t start = 0; start < count; start += block_size) {
        const auto p = periods[(start / block_size) % periods.size()];
        const auto context = block_size - 2 * p;
        for (std::size_t i = 0; i < context; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            TokenId id = seed & 0x7fffU;
            if (id == prior) {
                id ^= 1;
            }
            prior = id;
            tokens[start + i] = id;
        }
        for (unsigned i = 0; i < 2 * p; ++i) {
            tokens[start + context + i] = 32768 + i % p;
        }
    }
    return tokens;
}

Scores score(const std::vector<TokenId>& tokens) {
    Scores scores;
    LoopGuard guard;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto event = guard.observe_token(tokens[i]);
        const auto p = (i + 1) % block_size == 0 ? periods[i / block_size % periods.size()] : 0;
        if (p != 0) {
            ++scores.expected;
        }
        if (event) {
            if (p != 0 && event.period == p) {
                ++scores.correct;
            } else {
                ++scores.unexpected;
            }
        }
    }
    return scores;
}

double median_cost(const std::vector<TokenId>& tokens) {
    using Clock = std::chrono::steady_clock;
    LoopGuard guard;
    std::array<double, 7> elapsed{};
    std::uint64_t checksum = 0;
    for (auto& ns : elapsed) {
        guard.reset();
        const auto start = Clock::now();
        for (const auto id : tokens) {
            checksum += guard.observe_token(id).period;
        }
        const auto stop = Clock::now();
        ns = std::chrono::duration<double, std::nano>(stop - start).count() /
             static_cast<double>(tokens.size());
    }
    std::sort(elapsed.begin(), elapsed.end());
    const auto median = elapsed[elapsed.size() / 2];
    std::printf("%.2f ns/token, %.2f M tokens/s (checksum %llu)\n",
                median, 1000.0 / median, static_cast<unsigned long long>(checksum));
    return median;
}

} // namespace

int main() {
    auto tokens = make_stream();
    const auto scores = score(tokens);
    const auto predictions = scores.correct + scores.unexpected;
    const double recall = 100.0 * scores.correct / scores.expected;
    const double precision = predictions == 0 ? 0 : 100.0 * scores.correct / predictions;
    std::printf("%zu tokens/pass, median of 7 passes\n", tokens.size());
    std::printf("Mixed stream, periods 1/5/64, recall %.2f%% (%u/%u), precision %.2f%% (%u/%u)\n",
                recall, scores.correct, scores.expected, precision, scores.correct, predictions);
    std::printf("Mixed stream   ");
    const auto mixed = median_cost(tokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<TokenId>(i % 64);
    }
    std::printf("Period 64      ");
    const auto sustained = median_cost(tokens);

    LoopGuard guard;
    std::size_t false_hits = 0;
    for (const auto text : fixtures::structured) {
        guard.reset();
        false_hits += fixtures::count_hits(guard, text);
    }
    std::printf("Unmarked code, tables and lists, %zu false triggers across %zu samples\n",
                false_hits, fixtures::structured.size());
    if (scores.correct != scores.expected || scores.unexpected != 0 || false_hits != 0) {
        return 1;
    }
    if (mixed >= 50.0 || sustained >= 50.0) {
        std::puts("Median exceeded the 50 ns/token latency target.");
        return 2;
    }
    return 0;
}
