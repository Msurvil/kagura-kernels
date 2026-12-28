// SPDX-License-Identifier: MIT
#include "structured_json_dfa.hpp"
#include "workload.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace structured_json_dfa;
using Mask = std::vector<std::uint64_t>;

void brute(const ConstraintState& state, const std::vector<std::string>& vocab, Mask& mask) {
    std::fill(mask.begin(), mask.end(), 0);
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        if (allows_token(state, vocab[i])) mask[i / 64] |= std::uint64_t{1} << (i % 64);
    }
}

template<class Generate>
double measure(const std::vector<ConstraintState>& states, Generate generate) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> samples{};
    for (auto& us : samples) {
        const auto start = Clock::now();
        for (const auto& state : states) generate(state);
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
             static_cast<double>(states.size());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run(const workload::Case& task, std::size_t size) {
    const auto vocab = workload::vocabulary(size);
    const TokenMasker masker(vocab);
    const auto schema = Schema::compile(task.schema);
    std::vector<ConstraintState> states;
    auto state = schema.initial_state();
    for (char c : task.document) {
        states.push_back(state);
        if (!consume(state, std::string_view(&c, 1))) throw std::runtime_error("bad fixture");
    }
    if (!is_complete(state)) throw std::runtime_error("incomplete fixture");
    states.push_back(state);

    Mask expected(masker.word_count()), mask(masker.word_count());
    auto direct = [&](const auto& s) { brute(s, vocab, expected); };
    auto pruned = [&](const auto& s) {
        if (!masker.fill_mask(s, mask)) throw std::runtime_error("mask size");
    };
    for (const auto& s : states) {
        direct(s);
        pruned(s);
        if (expected != mask) throw std::runtime_error("mask mismatch");
    }
    const double baseline = measure(states, direct);
    const double trie = measure(states, pruned);
    std::cout << task.name << "  " << size << "  " << states.size() << "  "
              << std::fixed << std::setprecision(2) << baseline << "  " << trie
              << "  " << baseline / trie << "x\n";
}
} // namespace

int main() {
    std::cout << "schema  tokens  states  brute_us/step  trie_us/step  speedup\n";
    for (const auto& task : {workload::weather, workload::search})
        for (std::size_t size : {32768u, 65536u}) run(task, size);
}
