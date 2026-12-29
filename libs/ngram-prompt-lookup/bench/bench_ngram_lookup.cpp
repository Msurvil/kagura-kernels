// SPDX-License-Identifier: MIT
#include <ngram/prompt_lookup.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace ngram;
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::duration<double, std::nano>;
constexpr std::size_t lanes = 16;
constexpr std::size_t samples = 256;
constexpr std::size_t tail = 17;
constexpr std::size_t rounds = 7;
using Times = std::array<double, rounds>;

enum class Workload { code_edit, prose };

std::vector<Token> generate(Workload workload, std::size_t total, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Token> text;
    text.reserve(total + 16);
    while (text.size() < total) {
        const auto pos = text.size();
        if (workload == Workload::code_edit) {
            // Repeated statements with identifiers and occasional local edits.
            if (pos >= 128 && rng() % 4 != 0) {
                for (std::size_t j = 0; j < 16; ++j) {
                    auto t = text[pos - 128 + j];
                    if (rng() % 20 == 0) t = 100 + static_cast<Token>(rng() % 512);
                    text.push_back(t);
                }
            } else {
                const auto obj = 100 + static_cast<Token>(rng() % 24);
                const auto field = 200 + static_cast<Token>(rng() % 128);
                const auto value = 400 + static_cast<Token>(rng() % 64);
                text.insert(text.end(), {1,2,obj,3,field,4,value,5,6,obj,3,field,7,value,8,9});
            }
        } else if (pos >= 32 && rng() % 8 == 0) {
            // Reuse short phrases amidst common words and a long vocabulary tail.
            const auto length = 2 + rng() % 7;
            const auto start = rng() % (pos - length + 1);
            for (std::size_t j = 0; j < length; ++j) {
                const auto t = text[start + j];
                text.push_back(t);
            }
        } else {
            const auto word = rng() % 5 < 3 ? rng() % 64 : 64 + rng() % 8192;
            text.push_back(static_cast<Token>(word));
        }
    }
    text.resize(total);
    return text;
}

double median(Times times) {
    std::sort(times.begin(), times.end());
    return times[rounds / 2];
}

void run(Workload workload, std::size_t length, std::uint64_t& checksum) {
    std::array<PromptLookup, lanes> indices;
    std::array<std::vector<Token>, lanes> streams;
    for (std::size_t i = 0; i < lanes; ++i) {
        indices[i].reserve(length);
        streams[i] = generate(workload, length + samples * tail, static_cast<std::uint32_t>(42 + i));
        if (!indices[i].append(std::span(streams[i]).first(length))) std::abort();
    }

    Times update{}, propose{};
    std::size_t hits = 0;
    const auto repetitions = 262144 / length;
    for (std::size_t round = 0; round < rounds; ++round) {
        Ns elapsed{};
        for (std::size_t rep = 0; rep < repetitions; ++rep) {
            auto& index = indices[rep % lanes];
            index.clear();
            const auto input = std::span(streams[rep % lanes]).first(length);
            const auto start = Clock::now();
            for (auto token : input) {
                if (!index.append(token)) std::abort();
            }
            elapsed += Clock::now() - start;
            checksum += index.size();
        }
        update[round] = elapsed.count() / static_cast<double>(length * repetitions);

        // Vary the suffix at fixed context length. Time one query per index in
        // batches to amortize clock reads, with all history edits outside timing.
        elapsed = Ns{};
        for (std::size_t sample = 0; sample < samples; ++sample) {
            for (std::size_t i = 0; i < lanes; ++i) {
                const auto suffix = std::span(streams[i]).subspan(length + sample * tail, tail);
                if (!indices[i].rollback(length - tail) || !indices[i].append(suffix)) std::abort();
            }
            const auto start = Clock::now();
            for (const auto& index : indices) {
                const auto draft = index.propose();
                checksum += draft.source + draft.ngram + draft.tokens.size();
                hits += draft.ngram != 0;
            }
            elapsed += Clock::now() - start;
        }
        propose[round] = elapsed.count() / static_cast<double>(samples * lanes);
    }

    const auto hit_rate = 100.0 * static_cast<double>(hits) / (samples * lanes * rounds);
    std::cout << std::setw(10) << (workload == Workload::code_edit ? "code-edit" : "prose")
              << std::setw(8) << length / 1024 << "k" << std::fixed << std::setprecision(1)
              << std::setw(12) << median(update) << std::setw(14) << median(propose)
              << std::setw(10) << hit_rate << "%\n";
}

} // namespace

int main() {
    std::uint64_t checksum = 0;
    std::cout << "Default single draft, median of " << rounds << " runs\n"
              << "  workload  context    ns/token    ns/propose       hit\n";
    for (const auto workload : {Workload::code_edit, Workload::prose}) {
        for (const auto length : {1024U, 8192U, 32768U, 131072U}) {
            run(workload, length, checksum);
        }
    }
    std::cout << "checksum " << checksum << '\n';
}
