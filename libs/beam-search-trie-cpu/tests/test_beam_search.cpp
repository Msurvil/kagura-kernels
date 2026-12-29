// SPDX-License-Identifier: MIT
#include "beam_search_trie_cpu/beam_search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace beam_search;
using Sequence = std::vector<Token>;
using Row = std::vector<float>;
constexpr float off = -std::numeric_limits<float>::infinity();

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #__VA_ARGS__); \
    throw std::runtime_error("check failed"); \
} } while (false)

template<class Error, class Function>
void expect_error(Function function) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("missing expected exception");
}

Sequence read(const BeamSearchState& state, Hypothesis hypothesis) {
    Sequence result(hypothesis.length);
    CHECK(state.reconstruct_sequence(hypothesis.id, result) == result.size());
    return result;
}

double normalized(double raw, std::size_t length, double alpha) {
    return raw / std::pow((5.0 + static_cast<double>(length)) / 6.0, alpha);
}

void check_score(Hypothesis h, double raw, double alpha) {
    CHECK(h.log_prob == raw);
    CHECK(std::abs(h.score - normalized(raw, h.length, alpha)) < 1e-12);
}

// A prefix-dependent three-token model. Enumerate every path up to EOS or
// the horizon, without a beam, early stopping, or a bounded completion pool.
std::array<float, 3> model(const Sequence& prefix) {
    unsigned code = 1;
    for (Token t : prefix) {
        code = 2 * code + t;
    }
    const float a = static_cast<float>(code + 1);
    const float b = static_cast<float>(2 + code % 5);
    const float c = static_cast<float>(1 + code % 3);
    const float sum = a + b + c;
    return {std::log(a / sum), std::log(b / sum), std::log(c / sum)};
}

struct Path {
    Sequence tokens;
    double raw;
    std::size_t parent;
};

void enumerate(std::vector<Path>& completed, std::vector<Path>& remaining,
               Path path, std::size_t horizon) {
    const auto scores = model(path.tokens);
    for (Token t = 0; t < scores.size(); ++t) {
        Path next = path;
        next.raw += scores[t];
        next.tokens.push_back(t);
        if (t == 2) {
            completed.push_back(next);
        } else if (next.tokens.size() == horizon) {
            remaining.push_back(next);
        } else {
            enumerate(completed, remaining, next, horizon);
        }
    }
}

void exhaustive() {
    std::vector<Path> completed, remaining;
    enumerate(completed, remaining, {{}, 0.0, 0}, 4);
    CHECK(completed.size() == 15 && remaining.size() == 16);
    for (double alpha : {0.0, 0.6, 1.2}) {
        auto higher = [alpha](const Path& a, const Path& b) {
            return normalized(a.raw, a.tokens.size(), alpha) >
                   normalized(b.raw, b.tokens.size(), alpha);
        };
        std::sort(completed.begin(), completed.end(), higher);
        std::sort(remaining.begin(), remaining.end(), higher);
        for (unsigned capacity : {1u, 3u, 16u}) {
            BeamSearchState state({16, 4, capacity, 2, alpha});
            while (!state.should_stop()) {
                Row batch;
                for (const auto h : state.live()) {
                    const auto row = model(read(state, h));
                    batch.insert(batch.end(), row.begin(), row.end());
                }
                state.step(batch, 3);
            }
            CHECK(state.finished().size() == std::min<std::size_t>(capacity, completed.size()));
            auto compare = [&](std::span<const Hypothesis> actual, const std::vector<Path>& all) {
                std::vector<Sequence> seen;
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    const Sequence tokens = read(state, actual[i]);
                    CHECK(std::find(seen.begin(), seen.end(), tokens) == seen.end());
                    seen.push_back(tokens);
                    CHECK(actual[i].score == normalized(all[i].raw, all[i].tokens.size(), alpha));
                    CHECK(std::count_if(all.begin(), all.end(), [&](const Path& path) {
                        return path.tokens == tokens && path.raw == actual[i].log_prob;
                    }) == 1);
                }
            };
            compare(state.finished(), completed);
            if (capacity == 16) {
                CHECK(state.steps() == 4 && state.live().size() == remaining.size());
                compare(state.live(), remaining);
            }
        }
    }
}

void greedy() {
    std::mt19937 random(791);
    BeamSearchState state({1, 12, 4, 3, 1.2});
    // Adding either local score to this prefix first would create a false tie.
    state.step(Row{-1e30f, off, off, off}, 4);
    CHECK(state.step(Row{-2, -1, off, off}, 4).next_token[0] == 1);
    const std::array<Candidate, 2> final{{{3, -1}, {0, -2}}};
    state.step_topk(final, 2);
    CHECK(state.should_stop() && read(state, state.finished().front()) == Sequence{0, 1, 3});
    for (int episode = 0; episode < 100; ++episode) {
        state.reset();
        Sequence prefix;
        double raw = 0.0;
        for (int i = 0; i < 12; ++i) {
            Row row(7);
            for (float& score : row) {
                score = -static_cast<float>(random() % 5);
            }
            const auto best = std::max_element(row.begin(), row.end());
            const auto token = static_cast<Token>(best - row.begin());
            raw += *best;
            prefix.push_back(token);
            const auto result = state.step(row, 7);
            if (token == 3) {
                CHECK(state.should_stop() && state.live().empty());
                CHECK(result.next_token.empty() && state.finished().size() == 1);
                CHECK(read(state, state.finished()[0]) == prefix);
                check_score(state.finished()[0], raw, 1.2);
                break;
            }
            CHECK(state.finished().empty() && state.live().size() == 1);
            CHECK(result.parent_beam_idx[0] == 0 && result.next_token[0] == token);
            CHECK(read(state, state.live()[0]) == prefix);
            check_score(state.live()[0], raw, 1.2);
        }
        CHECK(state.should_stop());
    }
}

void length_penalty() {
    for (double alpha : {0.0, 0.6, 1.2}) {
        BeamSearchState s({2, 7, 3, 1, alpha});
        s.step(Row{-0.5f, -1.0f}, 2);
        s.step(Row{0, off}, 2);
        s.step(Row{-0.8f, -0.64f}, 2);
        for (int i = 0; i < 3; ++i) {
            s.step(Row{0, off}, 2);
        }
        s.step(Row{off, -0.3f}, 2);
        const Sequence expected = alpha == 0.0 ? Sequence{1, 3, 7}
                                  : alpha == 0.6 ? Sequence{3, 1, 7} : Sequence{7, 3, 1};
        CHECK(s.finished().size() == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto h = s.finished()[i];
            CHECK(h.length == expected[i]);
            const double raw = h.length == 1 ? -1.0 : h.length == 3 ? -0.5 - 0.64f
                                                                    : -0.5 - 0.8f - 0.3f;
            check_score(h, raw, alpha);
        }
    }
}

void ngram() {
    auto check = [](unsigned n, const Sequence& prefix, Row last, const Sequence& allowed) {
        BeamSearchState s({4, 10, 4, 5, 0.0, n});
        for (const auto t : prefix) {
            Row row(6, off);
            row[t] = 0.0f;
            s.step(row, 6);
            CHECK(s.live().size() == 1);
        }
        const auto result = s.step(last, 6);
        CHECK(std::ranges::equal(result.next_token, allowed));
        for (std::size_t i = 0; i < allowed.size(); ++i) {
            Sequence extended = prefix;
            extended.push_back(allowed[i]);
            CHECK(read(s, s.live()[i]) == extended);
        }
    };
    check(1, {0, 2}, {0, -2, 0, -1, off, off}, {3, 1});
    check(2, {1, 2, 1, 3, 1}, {off, -2, 0, 0, -1, off}, {4, 1});
    check(3, {1, 2, 1, 2}, {off, 0, -1, -2, off, off}, {2, 3});
    check(3, {1, 1, 1}, {off, 0, off, off, off, off}, {});
    check(0, {1, 1, 1}, {off, 0, off, off, off, off}, {1});
    check(11, {1, 1, 1}, {off, 0, off, off, off, off}, {1});
}

void stopping() {
    // Current normalized score loses, but a later EOS can still beat the pool.
    BeamSearchState s({2, 7, 1, 2, 1.0});
    s.step(Row{-1.1f, off, -1}, 3);
    const auto first = s.finished()[0];
    CHECK(!s.should_stop() && s.live()[0].score < first.score);
    for (int i = 0; i < 5; ++i) {
        s.step(Row{0, off, off}, 3);
        CHECK(!s.should_stop());
    }
    s.step(Row{off, off, 0}, 3);
    CHECK(s.should_stop() && s.finished()[0].length == 7);
    CHECK(read(s, first) == Sequence{2});  // Evicted IDs remain valid.
    s.reset();
    s.step(Row{-2, off, -1}, 3);
    CHECK(s.should_stop());  // Even the optimistic bound only ties.
    CHECK(s.step(Row{0, 0, 0}, 3).next_token.empty() && s.steps() == 1);

    BeamSearchState partial({2, 3, 2, 2});
    partial.step(Row{-5, off, -1}, 3);
    CHECK(!partial.should_stop());
    partial.step(Row{-2, off, -1}, 3);
    CHECK(partial.should_stop() && partial.finished().size() == 2);

    BeamSearchState horizon({2, 1, 1, 2});
    horizon.step(Row{-1, -2, off}, 3);
    CHECK(horizon.should_stop() && horizon.live().size() == 2 && horizon.finished().empty());
}

void eos() {
    for (unsigned width : {1u, 4u}) {
        BeamSearchState s({width, 3, 2, 0});
        CHECK(s.live().size() == 1 && read(s, s.live()[0]).empty());
        Row rows(width * 3, 0);  // Inactive rows must never produce root copies.
        rows[1] = rows[2] = off;
        const auto out = s.step(rows, 3);
        CHECK(out.next_token.empty() && out.parent_beam_idx.empty());
        CHECK(s.finished().size() == 1 && s.finished()[0].score == 0);
        CHECK(read(s, s.finished()[0]) == Sequence{0});
        CHECK(s.should_stop() && s.live().empty());
        s.reset();
        s.step(Row{off, off, off}, 3);
        CHECK(s.should_stop() && s.live().empty() && s.finished().empty());
    }
    BeamSearchState s({2, 4, 1, 0});
    s.step(Row{-0.1f, -3, -4}, 3);
    CHECK(s.should_stop() && s.finished().size() == 1 && s.live().size() == 2);
}

void ties() {
    BeamSearchState s({3, 4, 4, 3});
    auto out = s.step(Row{-1, -1, -1, -2}, 4);
    CHECK(std::ranges::equal(out.next_token, Sequence{0, 1, 2}));
    CHECK(std::ranges::equal(out.parent_beam_idx, Sequence{0, 0, 0}));
    const auto discarded = s.live()[0];
    out = s.step(Row{-5, -5, -5, -1, -1, -1, -1, -1, 0, -1, -1, -1}, 4);
    CHECK(std::ranges::equal(out.parent_beam_idx, Sequence{2, 1, 1}));
    CHECK(std::ranges::equal(out.next_token, Sequence{0, 0, 1}));
    CHECK(read(s, s.live()[0]) == Sequence{2, 0});
    CHECK(read(s, s.live()[1]) == Sequence{1, 0});
    CHECK(read(s, s.live()[2]) == Sequence{1, 1});
    CHECK(read(s, discarded) == Sequence{0});
    CHECK(s.finished().size() == 4 && read(s, s.finished()[0]) == Sequence{3});
    for (Token i = 0; i < 3; ++i) {
        CHECK(read(s, s.finished()[i + 1]) == Sequence{i, 3});
    }
    // An equal-scoring completion does not displace an earlier one.
    s.step(Row{off, off, off, -1, off, off, off, 0, off, off, off, 0}, 4);
    CHECK(read(s, s.finished().back()) == Sequence{2, 3});
}

void inputs() {
    for (Config cfg : {Config{0, 1, 1, 0}, Config{1, 0, 1, 0}, Config{2, 1, 0, 0},
                       Config{1, 1, 1, 0, -1}, Config{1, 2, 1, 0, 1e10},
                       Config{65536, 65536, 1, 0}}) {
        expect_error<std::invalid_argument>([&] { BeamSearchState invalid(cfg); });
    }
    BeamSearchState s({2, 5, 3, 2});
    expect_error<std::invalid_argument>([&] { s.step({}, 0); });
    expect_error<std::invalid_argument>([&] { s.step(Row{0, 0}, 2); });
    expect_error<std::invalid_argument>([&] { s.step(Row{0, 0}, 3); });
    expect_error<std::invalid_argument>([&] { s.step_topk(std::array<Candidate, 5>{}, 5); });
    const std::array<Candidate, 4> duplicates{{{1, -3}, {0, -1}, {1, -1}, {2, -4}}};
    const auto out = s.step_topk(duplicates, 4);
    CHECK(std::ranges::equal(out.next_token, Sequence{0, 1}));
    CHECK(s.finished().size() == 1 && s.live()[1].log_prob == -1);
    for (float bad : {1.0f, -off, std::numeric_limits<float>::quiet_NaN()}) {
        expect_error<std::invalid_argument>([&] { s.step(Row{0, 0, 0, -1, bad, 0}, 3); });
        const std::array<Candidate, 4> malformed{{{1, -2}, {2, -1}, {2, 0}, {2, bad}}};
        expect_error<std::invalid_argument>([&] { s.step_topk(malformed, 2); });
        CHECK(s.steps() == 1 && s.finished().size() == 1 && s.live().size() == 2);
    }
    expect_error<std::invalid_argument>([&] { s.step(Row{0, 0, 0}, 3); });
    s.step(Row{-2, -1, off, -4, -3, off}, 3);
    std::array<Token, 1> small{9};
    expect_error<std::length_error>([&] { s.reconstruct_sequence(s.live()[0].id, small); });
    CHECK(small[0] == 9);
    const auto id = s.live()[0].id;
    s.reset();
    expect_error<std::out_of_range>([&] { s.reconstruct_sequence(id, small); });
}

// Deliberately simple oracle: copy full paths, scan their n-grams, sort every
// extension and truncate. It shares no heap, node or blocking logic with the decoder.
bool repeats(const Sequence& path, std::size_t n) {
    if (!n || n >= path.size()) {
        return false;
    }
    const auto suffix = path.size() - n;
    for (std::size_t i = 0; i < suffix; ++i) {
        if (std::equal(path.data() + i, path.data() + i + n, path.data() + suffix)) {
            return true;
        }
    }
    return false;
}

struct Reference {
    Config config;
    std::vector<Path> live{{{}, 0, 0}};
    std::vector<Path> finished{};

    double score(const Path& path) const {
        return normalized(path.raw, path.tokens.size(), config.alpha);
    }

    void expand(const Row& rows, unsigned vocab) {
        std::vector<Path> paths;
        for (std::size_t b = 0; b < live.size(); ++b) {
            for (Token t = 0; t < vocab; ++t) {
                const float p = rows[b * vocab + t];
                if (p == off) {
                    continue;
                }
                auto path = live[b];
                path.tokens.push_back(t);
                if (!repeats(path.tokens, config.no_repeat_ngram_size)) {
                    path.raw += p;
                    path.parent = b;
                    paths.push_back(std::move(path));
                }
            }
        }
        live.clear();
        if (config.beam_width == 1 && !paths.empty()) {
            const auto best = std::max_element(paths.begin(), paths.end(),
                [](const Path& a, const Path& b) { return a.raw < b.raw; });
            std::iter_swap(paths.begin(), best);
            paths.resize(1);
        }
        for (auto& path : paths) {
            auto& destination = path.tokens.back() == config.eos_token ? finished : live;
            destination.push_back(std::move(path));
        }
        std::stable_sort(live.begin(), live.end(),
                         [](const Path& a, const Path& b) { return a.raw > b.raw; });
        std::stable_sort(finished.begin(), finished.end(),
                         [&](const Path& a, const Path& b) { return score(a) > score(b); });
        live.resize(std::min<std::size_t>(live.size(), config.beam_width));
        finished.resize(std::min<std::size_t>(finished.size(), config.max_finished));
    }

    void verify(const BeamSearchState& s, StepResult result, unsigned depth) const {
        CHECK(s.steps() == depth && s.live().size() == live.size());
        CHECK(s.finished().size() == finished.size());
        CHECK(result.next_token.size() == live.size() && result.parent_beam_idx.size() == live.size());
        for (std::size_t i = 0; i < live.size(); ++i) {
            CHECK(result.next_token[i] == live[i].tokens.back());
            CHECK(result.parent_beam_idx[i] == live[i].parent);
            CHECK(read(s, s.live()[i]) == live[i].tokens);
            check_score(s.live()[i], live[i].raw, config.alpha);
        }
        for (std::size_t i = 0; i < finished.size(); ++i) {
            CHECK(read(s, s.finished()[i]) == finished[i].tokens);
            check_score(s.finished()[i], finished[i].raw, config.alpha);
        }
        bool possible = false;
        for (const auto& path : live) {
            for (unsigned end = depth + 1; end <= config.max_steps; ++end) {
                if (finished.size() < config.max_finished ||
                    normalized(path.raw, end, config.alpha) > score(finished.back())) {
                    possible = true;
                }
            }
        }
        CHECK(s.should_stop() == !possible);
    }
};

void fuzz() {
    std::mt19937 random(0xBEA5u);
    auto pick = [&](unsigned bound) { return static_cast<unsigned>(random() % bound); };
    for (unsigned episode = 0; episode < 1000; ++episode) {
        const unsigned width = 1 + pick(5);
        const unsigned vocab = 1 + pick(12);
        const Config cfg{width, 1 + pick(9), 1 + pick(6), pick(vocab),
                         std::array{0.0, 0.6, 1.2}[pick(3)], pick(5)};
        for (bool sparse : {false, true}) {
            BeamSearchState state(cfg);
            Reference ref{cfg};
            for (unsigned depth = 1; depth <= cfg.max_steps; ++depth) {
                const unsigned k = pick(2) ? 2 * width : 1 + pick(2 * width);
                const auto nrows = pick(2) ? width : ref.live.size();
                Row dense(nrows * vocab, off);
                std::vector<Candidate> candidates;
                for (std::size_t b = 0; b < nrows; ++b) {
                    std::vector<Candidate> row;
                    for (Token t = 0; t < vocab; ++t) {
                        float log_prob = pick(5) ? -0.25f * static_cast<float>(pick(13)) : off;
                        row.push_back({t, log_prob});
                    }
                    if (sparse) {
                        std::stable_sort(row.begin(), row.end(), [](Candidate a, Candidate c) {
                            return a.log_prob > c.log_prob;
                        });
                        row.resize(k, {0, off});
                        std::shuffle(row.begin(), row.end(), random);
                        candidates.insert(candidates.end(), row.begin(), row.end());
                    }
                    for (const auto& entry : row) {
                        auto& p = dense[b * vocab + entry.token];
                        p = std::max(p, entry.log_prob);
                    }
                }
                const auto result = sparse ? state.step_topk(candidates, k) : state.step(dense, vocab);
                ref.expand(dense, vocab);
                ref.verify(state, result, depth);
                if (state.should_stop()) {
                    break;
                }
            }
            CHECK(state.should_stop());
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*function)();
    };
    constexpr Test tests[] = {
        {"exhaustive", exhaustive}, {"greedy", greedy}, {"length_penalty", length_penalty},
        {"ngram", ngram}, {"stopping", stopping}, {"eos", eos}, {"ties", ties},
        {"inputs", inputs}, {"fuzz", fuzz}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            try {
                test.function();
                return 0;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "%s\n", error.what());
                return 1;
            }
        }
    }
    return 2;
}
