// SPDX-License-Identifier: MIT
#include "bpe_fast_trie.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
using namespace bpe;
constexpr std::size_t vocab_size = 32'000;

// Only used for the three-byte BMP ranges in this synthetic vocabulary.
std::string glyph(unsigned int cp) {
    return {static_cast<char>(0xe0U | (cp >> 12)),
            static_cast<char>(0x80U | ((cp >> 6) & 63U)),
            static_cast<char>(0x80U | (cp & 63U))};
}

Tokenizer make_tokenizer() {
    // Map keys own the views until construction. Each ordinary multibyte
    // piece has one rule joining its prefix and its final byte.
    std::map<std::string, TokenId> ids;
    std::vector<Token> tokens;
    std::vector<Merge> merges;
    const auto add = [&](const std::string& bytes, bool special) {
        const auto id = static_cast<TokenId>(tokens.size());
        const auto [it, inserted] = ids.emplace(bytes, id);
        if (inserted) {
            tokens.push_back({it->first, special});
        }
        return it->second;
    };
    for (unsigned int i = 0; i < 256; ++i) {
        add(std::string(1, static_cast<char>(i)), false);
    }
    add("<doc>", true);
    const auto learn = [&](const std::string& word) {
        TokenId left = static_cast<unsigned char>(word.front());
        for (std::size_t n = 2; n <= word.size() && tokens.size() < vocab_size; ++n) {
            const auto before = tokens.size();
            const auto result = add(word.substr(0, n), false);
            if (tokens.size() != before) {
                const TokenId right = static_cast<unsigned char>(word[n - 1]);
                merges.push_back({left, right, result, static_cast<std::uint32_t>(merges.size())});
            }
            left = result;
        }
    };
    for (const auto* word : {
             "the", "and", "from", "with", "for", "this", "every", "under", "that", "small",
             "slow", "quiet", "light", "window", "across", "river", "through", "along", "road",
             "house", "stone", "morning", "water", "over", "wind", "green", "tree", "ing",
             "ed", "ly", "er", "st", "in", "on", "at", "an", "of", "to", "it", "as", "is",
             "return", "const", "auto", "int", "size", "std::", "while", "value", "index",
             "array", "sum", "count", "void", "if", "++", "+=", "==", " != ", " = ", "  ",
             "    ", ";\n", ") {\n", "};", "。", "、", "，"}) {
        learn(word);
    }
    for (unsigned int cp = 0x4e00; cp <= 0x9fff; ++cp) {
        learn(glyph(cp));
    }
    for (unsigned int cp = 0xac00; cp <= 0xd7a3 && tokens.size() < vocab_size; ++cp) {
        learn(glyph(cp));
    }
    if (tokens.size() != vocab_size) {
        throw std::runtime_error("wrong benchmark vocabulary size");
    }
    return Tokenizer(tokens, merges);
}

// Calibrate to at least 40 ms per sample, then report the median time per
// document. Construction, validation and scratch allocation are untimed.
template <class Run>
double measure(Run run) {
    using Clock = std::chrono::steady_clock;
    const auto sample = [&](std::size_t repeats) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            run();
        }
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    std::size_t repeats = 1;
    while (sample(repeats) < 0.04) {
        repeats *= 2;
    }
    std::array<double, 5> times{};
    for (double& time : times) {
        time = sample(repeats) / static_cast<double>(repeats);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void benchmark(const Tokenizer& tokenizer, std::string_view name, std::string_view passage) {
    std::string input;
    for (unsigned int line = 0; input.size() < 32 * 1024; ++line) {
        if (line % 32 == 0) {
            input += "<doc>";
        }
        input += passage;
        if (name == "CJK") {
            input += glyph(0x4e00 + (line * 103U) % 0x5200);
        } else {
            input += std::to_string(line);
        }
        input += '\n';
    }

    Scratch scratch;
    std::vector<TokenId> ids;
    std::string output;
    scratch.reserve(input.size());
    ids.reserve(input.size());
    output.reserve(input.size());
    const auto encode = [&] { tokenizer.encode(input, ids, scratch); };
    const auto decode = [&] {
        output.clear();
        StreamDecoder decoder(tokenizer);
        for (auto id : ids) {
            decoder.push(id, output);
        }
        decoder.flush(output);
    };
    encode();
    decode();
    if (output != input) {
        throw std::runtime_error("benchmark failed round trip");
    }
    const auto encode_seconds = measure(encode);
    const auto decode_seconds = measure(decode);
    if (output != input) {
        throw std::runtime_error("inconsistent benchmark output");
    }
    const auto count = static_cast<double>(ids.size());
    std::cout << std::left << std::setw(9) << name << std::right
              << std::setw(9) << input.size() << std::setw(10) << ids.size()
              << std::fixed << std::setprecision(2)
              << std::setw(12) << static_cast<double>(input.size()) / 1e6 / encode_seconds
              << std::setw(14) << count / 1e6 / encode_seconds
              << std::setw(13) << decode_seconds * 1e9 / count << '\n';
}

} // namespace

int main() {
    const auto tokenizer = make_tokenizer();
    std::cout << tokenizer.vocab_size() << " vocabulary entries, median of 5 samples\n"
              << "workload     bytes    tokens        MB/s    M tokens/s     ns/token\n";
    benchmark(tokenizer, "prose",
              "A small boat drifted along the river in the morning light. "
              "The wind moved through the green trees and across the quiet water. "
              "From the stone house, every window looked out over the road. Page ");
    benchmark(tokenizer, "code",
              "int sum(const std::array<int, 64>& values) {\n"
              "    int result = 0;\n"
              "    for (auto value : values) {\n"
              "        if (value != 0) result += value;\n"
              "    }\n"
              "    return result;\n"
              "} // case ");
    benchmark(tokenizer, "CJK",
              "清晨的河水映着远处的山，微风吹过岸边的柳树。"
              "春の光が窓から入り、川の向こうに小さな橋が見える。"
              "아침 햇살이 강물 위에 비치고 작은 배가 지나간다。");
}
