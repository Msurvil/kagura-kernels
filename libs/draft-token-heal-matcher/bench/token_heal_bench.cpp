#include "token_heal/reconciler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;
using token_heal::TokenId;

constexpr std::size_t entries = 65536;
constexpr std::size_t queries = 131072;
constexpr std::size_t rounds = 5;

// Begin with single bytes and a complete set of pairs over a 64-byte alphabet.
// Every later piece merges an earlier piece with one more byte.
std::vector<std::string> make_pieces() {
    std::vector<std::string> pieces;
    pieces.reserve(entries);
    for (int byte = 0; byte < 256; ++byte) {
        pieces.emplace_back(1, static_cast<char>(byte));
    }
    for (int left = 32; left < 96; ++left) {
        for (int right = 32; right < 96; ++right) {
            pieces.push_back({static_cast<char>(left), static_cast<char>(right)});
        }
    }
    for (std::size_t i = 256; pieces.size() < entries; ++i) {
        for (std::size_t branch = 0; branch < 2; ++branch) {
            const auto byte = static_cast<char>(32 + (i * 17 + branch * 29) % 64);
            pieces.push_back(pieces[i] + byte);
        }
    }
    return pieces;
}

struct Sample {
    std::array<TokenId, 3> prompt;
    std::array<TokenId, 8> draft;
    TokenId merged;
    std::size_t prefix_length;
};

std::vector<Sample> make_samples(const std::vector<std::string>& pieces) {
    std::mt19937 rng(0x4823u);
    std::vector<Sample> samples(4096);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        auto& sample = samples[i];
        // Length five starts after the singles, pairs, triples and quadruples.
        sample.merged = static_cast<TokenId>(256 + 4096 * 7 + rng() % 32768);
        sample.prefix_length = 1 + i % 4;
        const auto& bytes = pieces.at(sample.merged);
        sample.prompt = {10, static_cast<TokenId>(bytes[0]), static_cast<TokenId>(bytes[1])};
        for (std::size_t j = 0; j < 3; ++j) {
            sample.draft[j] = static_cast<TokenId>(bytes.at(2 + j));
        }
        for (std::size_t j = 3; j < sample.draft.size(); ++j) {
            sample.draft[j] = static_cast<TokenId>(256 + rng() % 4096);
        }
    }
    return samples;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double median(std::array<double, rounds> values) {
    std::sort(values.begin(), values.end());
    return values[rounds / 2];
}

} // namespace

int main() {
    const auto pieces = make_pieces();
    const auto samples = make_samples(pieces);
    std::array<double, rounds> build{}, masks{}, heal{};
    std::uint64_t checksum = 0;
    for (std::size_t round = 0; round < rounds; ++round) {
        auto input = pieces;
        auto start = Clock::now();
        const token_heal::Vocabulary vocab(std::move(input));
        build[round] = elapsed(start);

        std::vector<token_heal::MaskWord> mask(vocab.mask_words());
        start = Clock::now();
        for (std::size_t i = 0; i < queries; ++i) {
            const auto& sample = samples[i % samples.size()];
            const auto prefix = vocab.piece(sample.merged).substr(0, sample.prefix_length);
            vocab.write_prefix_mask(prefix, mask);
            checksum += mask[sample.merged / 64];
        }
        masks[round] = elapsed(start);

        token_heal::SpeculativeHealReconciler matcher(vocab, 32, 32);
        start = Clock::now();
        for (std::size_t i = 0; i < queries; ++i) {
            const auto& sample = samples[i % samples.size()];
            const auto result = matcher.heal(sample.prompt, sample.draft, 2);
            if (!result || !result->exact_match || result->rollback_token != 1) {
                throw std::runtime_error("Unexpected synthetic match");
            }
            checksum += result->reconciled_tokens[1] + result->token_offsets.back();
        }
        heal[round] = elapsed(start);
    }
    const auto rate = queries / median(heal);
    std::cout << "entries=" << entries << " queries=" << queries << " rounds=" << rounds
              << " K=8 rewind=2 (medians)\n"
              << std::fixed << std::setprecision(3)
              << "trie build: " << median(build) * 1e3 << " ms\n"
              << "prefix-mask query: " << median(masks) * 1e6 / queries << " us\n"
              << "heal reconciliation: " << rate / 1e6 << " M windows/s, "
              << rate * 8 / 1e6 << " M draft tokens/s\n"
              << "checksum=" << checksum << '\n';
}
