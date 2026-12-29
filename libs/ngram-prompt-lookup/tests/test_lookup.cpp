// SPDX-License-Identifier: MIT
#include <ngram/prompt_lookup.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ngram;
using View = std::span<const Token>;

[[noreturn]] void fail(const char* expression, int line) {
    std::cerr << "Check failed on line " << line << " (" << expression << ")\n";
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

bool equal(View a, View b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
}

struct Matches {
    std::size_t length = 0;
    std::vector<std::size_t> sources;
};

// Brute force, oldest first, without any hashes or index state.
Matches scan(View sequence, Config cfg) {
    for (auto n = cfg.max_ngram; n >= cfg.min_ngram; --n) {
        Matches matches{n, {}};
        for (std::size_t pos = n; pos < sequence.size(); ++pos) {
            if (equal(sequence.subspan(pos - n, n), sequence.last(n))) {
                matches.sources.push_back(pos);
            }
        }
        if (!matches.sources.empty()) return matches;
    }
    return {};
}

View after(View sequence, std::size_t pos, Config cfg) {
    return sequence.subspan(pos).first(std::min(sequence.size() - pos, cfg.draft_len));
}

void check_tree(PromptLookup& lookup, Config cfg, View sequence, const Matches& matches,
                GroupBy by) {
    struct Expected {
        std::size_t source;
        std::size_t frequency;
    };
    std::vector<Expected> groups;
    for (auto pos : matches.sources) {
        const auto it = std::find_if(groups.begin(), groups.end(), [&](Expected x) {
            if (by == GroupBy::next_token) return sequence[pos] == sequence[x.source];
            return equal(after(sequence, pos, cfg), after(sequence, x.source, cfg));
        });
        if (it == groups.end()) {
            groups.push_back({pos, 1});
        } else {
            ++it->frequency;
            if (cfg.prefer_recent) it->source = pos;
        }
    }
    std::sort(groups.begin(), groups.end(), [cfg](Expected a, Expected b) {
        if (a.frequency == b.frequency) {
            return cfg.prefer_recent ? a.source > b.source : a.source < b.source;
        }
        return a.frequency > b.frequency;
    });
    groups.resize(std::min(groups.size(), cfg.top_m));
    const auto tree = lookup.propose_top(by);
    CHECK(tree.ngram == (groups.empty() ? 0 : matches.length));
    CHECK(tree.candidates.size() == groups.size());
    std::vector<bool> seen(tree.nodes.size());
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& c = tree.candidates[i];
        CHECK(c.source == groups[i].source);
        CHECK(c.frequency == groups[i].frequency);
        CHECK(equal(c.tokens, after(sequence, c.source, cfg)));
        auto node = c.leaf;
        for (auto j = c.tokens.size(); j > 0; --j) {
            CHECK(node < tree.nodes.size());
            seen[node] = true;
            CHECK(tree.nodes[node].token == c.tokens[j - 1]);
            const auto parent = tree.nodes[node].parent;
            CHECK(parent == no_parent || parent < node);
            node = parent;
        }
        CHECK(node == no_parent);
    }
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        CHECK(seen[i]);
        for (std::size_t j = 0; j < i; ++j) {
            CHECK(tree.nodes[i].parent != tree.nodes[j].parent ||
                  tree.nodes[i].token != tree.nodes[j].token);
        }
    }
}

void verify(PromptLookup& lookup, Config cfg, View sequence) {
    CHECK(lookup.size() == sequence.size());
    CHECK(equal(lookup.history(), sequence));
    const auto matches = scan(sequence, cfg);
    const Draft d = std::as_const(lookup).propose();
    CHECK(d.ngram == matches.length);
    if (matches.sources.empty()) {
        CHECK(d.tokens.empty());
    } else {
        CHECK(d.source == (cfg.prefer_recent ? matches.sources.back() : matches.sources.front()));
        CHECK(equal(d.tokens, after(sequence, d.source, cfg)));
    }
    check_tree(lookup, cfg, sequence, matches, GroupBy::draft);
    check_tree(lookup, cfg, sequence, matches, GroupBy::next_token);
}

void basic() {
    for (const auto cfg : {Config{0, 2}, Config{3, 2}, Config{1, max_order + 1}, Config{1, 1, 0}}) {
        try {
            PromptLookup invalid(cfg);
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    }

    PromptLookup lookup;
    lookup.reserve(0);
    CHECK(lookup.capacity() == 0);
    CHECK(!lookup.append(7));
    CHECK(lookup.append(View{}));
    CHECK(lookup.truncate(0));
    CHECK(!lookup.rollback(1));
    verify(lookup, {}, {});
    constexpr std::array<Token, 12> stream{7, 2, 3, 4, 9, 2, 3, 5, 8, 7, 2, 3};
    lookup.reserve(stream.size());
    for (std::size_t i = 0; i < stream.size(); ++i) {
        CHECK(lookup.append(stream[i]));
        verify(lookup, {}, View(stream).first(i + 1));
    }
    // An older 3-gram beats the more recent 2-gram.
    CHECK(lookup.propose().ngram == 3);
    CHECK(lookup.propose().tokens.front() == 4);
    CHECK(!lookup.append(1));
    CHECK(!lookup.append(stream));
    CHECK(!lookup.truncate(stream.size() + 1));
    lookup.reserve(1);
    CHECK(lookup.capacity() == stream.size());
    lookup.reserve(stream.size() + 1);
    CHECK(!lookup.append(stream));
    verify(lookup, {}, stream);
    lookup.reserve(100);
    CHECK(lookup.append(lookup.propose().tokens));
    verify(lookup, {}, lookup.history());
    PromptLookup moved(std::move(lookup));
    CHECK(lookup.size() == 0);
    CHECK(moved.size() == stream.size() + 8);
    lookup = std::move(moved);
    verify(lookup, {}, lookup.history());
    lookup.clear();
    CHECK(lookup.capacity() == 100);
    constexpr Token lo = (std::numeric_limits<Token>::min)();
    constexpr Token hi = (std::numeric_limits<Token>::max)();
    constexpr std::array<Token, 6> signed_ids{lo, hi, -1, 0, lo, hi};
    CHECK(lookup.append(signed_ids));
    verify(lookup, {}, signed_ids);
    CHECK(lookup.propose().tokens.front() == -1);
    if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
        try {
            lookup.reserve((std::numeric_limits<std::size_t>::max)());
            CHECK(false);
        } catch (const std::length_error&) {}
        verify(lookup, {}, signed_ids);
    }
}

void ranking() {
    constexpr std::array<Token, 26> input{
        1,2,7,8, 1,2,9,8, 1,2,7,8, 1,2,7,6, 1,2,9,8, 1,2,4,3, 1,2};
    for (bool recent : {true, false}) {
        for (std::size_t m : {1U, 2U, 4U, 100U}) {
            const Config cfg{2, 2, 2, recent, m};
            PromptLookup lookup(cfg);
            lookup.reserve(input.size());
            CHECK(lookup.append(input));
            verify(lookup, cfg, input);
            CHECK(lookup.propose().source == (recent ? 22U : 2U));
            const auto full = lookup.propose_top();
            CHECK(full.candidates[0].frequency == 2);
            CHECK(full.candidates[0].source == (recent ? 18U : 2U));
            if (m >= 4) CHECK(full.nodes.size() == 7);
            const auto next = lookup.propose_top(GroupBy::next_token);
            CHECK(next.candidates[0].frequency == 3);
            CHECK(next.candidates[0].source == (recent ? 14U : 2U));
        }
    }
}

void rollback() {
    constexpr Config cfg{2, 2, 3, true, 4};
    PromptLookup lookup(cfg);
    lookup.reserve(40);
    constexpr std::array<Token, 6> prompt{4, 5, 11, 12, 4, 5};
    constexpr std::array<Token, 4> rejected{-111, -222, 4, 5};
    CHECK(lookup.append(prompt));
    for (int i = 0; i < 20; ++i) {
        CHECK(lookup.append(rejected));
        CHECK(lookup.propose().tokens.front() == -111);
        CHECK(lookup.rollback(prompt.size()));
        verify(lookup, cfg, prompt);
        CHECK(lookup.propose_top().candidates.size() == 1);
        CHECK(lookup.propose().tokens.front() == 11);
        const std::array<Token, 4> replacement{99, i, 4, 5};
        CHECK(lookup.append(replacement));
        CHECK(lookup.propose().tokens.front() == 99);
        for (auto c : lookup.propose_top().candidates) {
            for (auto t : c.tokens) CHECK(t != -111 && t != -222);
        }
        CHECK(lookup.truncate(prompt.size()));
    }
    CHECK(lookup.truncate(0));
    CHECK(lookup.append(View(prompt).last(2)));
    CHECK(lookup.propose().tokens.empty());
    lookup.clear();
    verify(lookup, cfg, {});
}

void degenerate() {
    constexpr Config cfg{1, max_order, 12, true, 20};
    PromptLookup lookup(cfg);
    std::vector<Token> repeats(4096, 0);
    lookup.reserve(repeats.size());
    CHECK(lookup.append(repeats));
    verify(lookup, cfg, repeats);
    CHECK(lookup.propose().ngram == max_order);
    CHECK(lookup.propose().tokens.size() == 1);
    const auto tree = lookup.propose_top();
    CHECK(tree.candidates.size() == cfg.draft_len);
    CHECK(tree.nodes.size() == cfg.draft_len);
    CHECK(tree.candidates[0].frequency == repeats.size() - max_order - cfg.draft_len + 1);
    for (std::size_t i = 75; i > 0; --i) {
        CHECK(lookup.rollback(i));
        verify(lookup, cfg, View(repeats).first(i));
    }
    lookup.clear();
    for (std::size_t i = 0; i < repeats.size(); ++i) repeats[i] = static_cast<Token>(i % 2);
    CHECK(lookup.append(repeats));
    verify(lookup, cfg, repeats);
    CHECK(lookup.propose().tokens.size() == 2);

    PromptLookup bounded({1, 1, 3, true, 20, 5});
    bounded.reserve(repeats.size());
    CHECK(bounded.append(repeats));
    auto limited = bounded.propose_top(GroupBy::next_token);
    CHECK(limited.candidates.size() == 1);
    CHECK(limited.candidates[0].frequency == 5);
    CHECK(bounded.rollback(4));
    CHECK(bounded.propose_top().candidates.size() == 1);
}

void collisions() {
    // [1, 0] and [0, base] have identical polynomial hashes.
    constexpr Token base = 1'000'000'021;
    constexpr std::array<Token, 8> input{1, 0, 7, 0, base, 8, 1, 0};
    constexpr Config cfg{2, 2, 2, true, 5};
    PromptLookup lookup(cfg);
    lookup.reserve(32);
    CHECK(lookup.append(input));
    verify(lookup, cfg, input);
    CHECK(lookup.propose().source == 2);
    CHECK(lookup.truncate(3));
    CHECK(lookup.append(View(input).last(2)));
    CHECK(lookup.propose().source == 2);
    lookup.clear();
    constexpr std::array<Token, 14> drafts{3,4,1,0, 3,4,0,base, 3,4,1,0, 3,4};
    CHECK(lookup.append(drafts));
    verify(lookup, cfg, drafts);
    CHECK(lookup.propose_top().candidates.size() == 2);

    PromptLookup capped({2, 2, 2, true, 5, 1});
    capped.reserve(32);
    CHECK(capped.append(input));
    CHECK(capped.propose().tokens.empty());
    CHECK(capped.propose_top().candidates.empty());
}

void differential() {
    const auto start = std::chrono::steady_clock::now();
    std::mt19937 rng(0x7459U);
    constexpr std::array<Config, 5> configs{{
        {2, 6, 8, true, 4}, {1, 4, 5, false, 3}, {3, 3, 1, true, 5},
        {1, 9, 11, true, 2}, {2, 12, 4, true, 0}
    }};
    std::size_t steps = 0;
    for (const auto cfg : configs) {
        PromptLookup lookup(cfg);
        std::vector<Token> model;
        lookup.reserve(96);
        for (int i = 0; i < 10'000; ++i) {
            if (i == 5000) lookup.reserve(193);
            const auto choice = rng() % 100;
            if (choice < 60) {
                const auto alphabet = (i / 500) % 2 ? 3U : 17U;
                std::array<Token, 5> batch{};
                const std::size_t n = choice < 50 ? 1 : 2 + rng() % 4;
                for (std::size_t j = 0; j < n; ++j) {
                    if (model.size() >= n && rng() % 3 == 0) {
                        batch[j] = model[model.size() - n + j];
                    } else {
                        batch[j] = static_cast<Token>(rng() % alphabet) - 1;
                    }
                }
                const auto added = View(batch).first(n);
                const bool ok = n + model.size() <= lookup.capacity();
                CHECK((n == 1 ? lookup.append(batch[0]) : lookup.append(added)) == ok);
                if (ok) model.insert(model.end(), added.begin(), added.end());
            } else if (choice < 80) {
                const auto len = choice == 60 ? rng() % (model.size() + 2)
                    : model.size() - std::min<std::size_t>(model.size(), rng() % 7);
                CHECK((choice % 2 ? lookup.rollback(len) : lookup.truncate(len)) ==
                      (len <= model.size()));
                if (len <= model.size()) model.resize(len);
            } else {
                (void)lookup.propose();
            }
            verify(lookup, cfg, model);
            ++steps;
        }
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    CHECK(steps == 50'000);
    std::cout << steps << " operations verified in " << elapsed.count() << " s\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "basic") basic();
    else if (name == "ranking") ranking();
    else if (name == "rollback") rollback();
    else if (name == "degenerate") degenerate();
    else if (name == "collisions") collisions();
    else if (name == "differential") differential();
    else return 2;
}
