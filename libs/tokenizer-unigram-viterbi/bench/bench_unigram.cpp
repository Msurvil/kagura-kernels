// SPDX-License-Identifier: MIT
#include <unigram/unigram.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {

constexpr std::size_t vocab_size = 32'000;
constexpr std::size_t input_bytes = 256 * 1024;

std::string corpus(bool code, std::size_t bytes, unsigned seed) {
    constexpr std::array nouns{"river", "tide", "storm", "bridge", "forest", "harbor", "cloud",
                               "valley", "island", "shore", "hill", "field", "tower", "village"};
    constexpr std::array adjectives{"quiet", "wide", "open", "dark", "sunlit", "distant",
                                    "green", "hidden", "high", "northern", "rocky", "silver"};
    constexpr std::array verbs{"passed", "reached", "watched", "sketched", "studied", "found"};
    std::mt19937_64 rng(seed);
    const auto pick = [&](const auto& words) { return std::string(words[rng() % words.size()]); };
    std::string text;
    text.reserve(bytes + 256);
    while (text.size() < bytes) {
        const auto noun = pick(nouns);
        const auto adj = pick(adjectives);
        if (code) {
            const auto id = adj + "_" + noun + "_" + std::to_string(rng() % 100000);
            text += "float " + id + "(float x, int count) {\n";
            text += "    for (int i = 0; i < count; ++i) {\n";
            text += "        x += " + pick(nouns) + "[i] * ";
            text += std::to_string(rng() % 1000) + ".0f;\n";
            text += "    }\n    return x / " + std::to_string(1 + rng() % 99) + ".0f;\n}\n";
        } else {
            text += "We " + pick(verbs) + " the " + adj + " " + noun;
            text += " near the " + pick(nouns) + ". Beyond the ";
            text += pick(adjectives) + " ";
            text += pick(nouns) + ", we ";
            text += pick(verbs) + " another ";
            text += pick(nouns) + ".\n";
        }
    }
    text.resize(bytes);
    return text;
}

unigram::PieceTrie make_model() {
    // Count short substrings of separately generated text, breaking frequency ties by bytes.
    const std::array training{corpus(false, input_bytes, 1), corpus(true, input_bytes, 2)};
    std::unordered_map<std::string_view, unsigned> counts;
    for (std::string_view text : training) {
        for (std::size_t i = 0; i < text.size(); ++i) {
            for (std::size_t n = 1; n <= 12 && i + n <= text.size(); ++n) {
                // Allow a leading space but avoid learning entire multi-word phrases.
                if (n > 1 && (text[i + n - 1] == ' ' || text[i + n - 1] == '\n')) {
                    break;
                }
                ++counts[text.substr(i, n)];
            }
        }
    }
    constexpr auto ordinary = vocab_size - 256;
    if (counts.size() < ordinary) {
        throw std::runtime_error("insufficient distinct pieces");
    }
    std::vector<std::pair<std::string_view, unsigned>> candidates(counts.begin(), counts.end());
    std::partial_sort(candidates.begin(), candidates.begin() + ordinary, candidates.end(),
                      [](const auto& a, const auto& b) {
                          return a.second == b.second ? a.first < b.first : a.second > b.second;
                      });
    candidates.resize(ordinary);
    double total = 0;
    for (const auto& entry : candidates) {
        total += entry.second;
    }
    std::vector<unigram::Piece> vocabulary;
    vocabulary.reserve(vocab_size);
    for (const auto& [text, count] : candidates) {
        vocabulary.push_back({std::string(text), static_cast<float>(std::log(count / total))});
    }
    return unigram::PieceTrie(std::move(vocabulary));
}

void measure(const unigram::PieceTrie& trie, std::string_view name, std::string_view input) {
    using Clock = std::chrono::steady_clock;
    unigram::ViterbiScratch scratch(input.size());
    const auto warmup = encode_viterbi(trie, input, scratch);
    if (trie.decode(warmup) != input) {
        throw std::runtime_error("benchmark round-trip failed");
    }

    const auto token_count = warmup.size();
    constexpr int repetitions = 4;
    std::array<double, 5> elapsed{};
    for (auto& seconds : elapsed) {
        std::size_t tokens = 0;
        const auto start = Clock::now();
        for (int repetition = 0; repetition < repetitions; ++repetition) {
            tokens += encode_viterbi(trie, input, scratch).size();
        }
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (tokens != repetitions * token_count) {
            throw std::runtime_error("inconsistent number of tokens");
        }
    }
    std::sort(elapsed.begin(), elapsed.end());
    const double scale = repetitions / (1.0e6 * elapsed[elapsed.size() / 2]);
    std::cout << name << "  " << input.size() << " bytes  " << token_count << " tokens  "
              << static_cast<double>(input.size()) * scale << " MB/s  "
              << static_cast<double>(token_count) * scale << " M tokens/s\n";
}

}  // namespace

int main() {
    const auto trie = make_model();
    std::cout << "Viterbi, " << trie.size() << " pieces, median of 5 batches of 4 encodes\n"
              << std::fixed << std::setprecision(2);
    measure(trie, "prose", corpus(false, input_bytes, 3));
    measure(trie, "code ", corpus(true, input_bytes, 4));
}
