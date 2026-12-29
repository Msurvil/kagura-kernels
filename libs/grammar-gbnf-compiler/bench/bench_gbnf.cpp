// SPDX-License-Identifier: MIT
#include <gbnf/gbnf.hpp>
#include "../examples/grammars.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::string_view_literals;

constexpr std::array json_input{
    "{"sv, "\""sv, "name"sv, "\":"sv, " "sv, "\""sv, "blue"sv, "\""sv, ", "sv,
    "\""sv, "items"sv, "\":"sv, "["sv, "12"sv, ","sv, "-"sv, "3"sv, "."sv, "5"sv,
    ","sv, "true"sv, ","sv, "null"sv, ","sv, "{}"sv, "]"sv, "}"sv
};
constexpr std::array arithmetic_input{
    "("sv, "12"sv, "."sv, "5"sv, " "sv, "+"sv, " "sv, "7"sv, ")"sv, " "sv, "*"sv,
    " "sv, "-"sv, "3"sv, "/"sv, "("sv, "42"sv, "-"sv, "1"sv, ")"sv
};

gbnf::Vocabulary make_vocab() {
    std::vector<std::string> tokens;
    std::unordered_set<std::string> unique;
    auto add = [&](const std::string& token) {
        if (tokens.size() < 32768 && unique.insert(token).second) tokens.push_back(token);
    };
    for (int i = 0; i < 256; ++i) add(std::string(1, static_cast<char>(i)));
    for (auto part : json_input) add(std::string(part));
    for (auto part : arithmetic_input) add(std::string(part));
    for (int i = 0; tokens.size() < 32768; ++i) {
        std::string word;
        for (int n = i; word.size() < 4; n /= 26) word += static_cast<char>('a' + n % 26);
        const auto digits = std::to_string(i + 10);
        add(word);
        add(" " + word);
        add("\"" + word + "\"");
        add(digits);
        add(" " + digits);
        add(word + digits);
    }
    return gbnf::Vocabulary(tokens);
}

double micros(Clock::duration d) {
    return std::chrono::duration<double, std::micro>(d).count();
}

void measure(std::string_view label, std::string_view source, const gbnf::Vocabulary& vocab,
             std::span<const std::string_view> input) {
    const auto grammar = gbnf::Grammar::compile(source);
    constexpr int compiles = 500;
    auto begin = Clock::now();
    for (int i = 0; i < compiles; ++i) (void)gbnf::Grammar::compile(source);
    const auto compile_us = micros(Clock::now() - begin) / compiles;

    std::vector<gbnf::GrammarState> prefixes;
    auto cursor = grammar.start();
    for (auto token : input) {
        prefixes.push_back(cursor.snapshot());
        if (!cursor.advance_token(token)) throw std::runtime_error("invalid benchmark prefix");
    }
    if (!cursor.can_finish()) throw std::runtime_error("incomplete benchmark input");

    std::vector<std::uint64_t> mask(vocab.mask_words());
    std::size_t checksum = 0;
    double elapsed = 0;
    constexpr int passes = 10;
    for (int pass = 0; pass <= passes; ++pass) {
        for (const auto& state : prefixes) {
            begin = Clock::now();
            gbnf::compute_token_mask(state, vocab, mask);
            const auto duration = Clock::now() - begin;
            if (pass > 0) elapsed += micros(duration);
            for (auto word : mask) checksum += static_cast<std::size_t>(std::popcount(word));
        }
    }
    std::cout << label << "  compile " << compile_us << " us  mask "
              << elapsed / (passes * static_cast<double>(prefixes.size()))
              << " us/step  checksum " << checksum << '\n';
}

} // namespace

int main() {
    const auto vocab = make_vocab();
    std::cout << std::fixed << std::setprecision(2) << vocab.size() << " tokens\n";
    measure("JSON", examples::json, vocab, json_input);
    measure("Arithmetic", examples::arithmetic, vocab, arithmetic_input);
}
