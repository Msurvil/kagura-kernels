// SPDX-License-Identifier: MIT
#include <unigram/unigram.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using namespace unigram;
using namespace std::string_literals;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

template<class Error, class Action>
void expect_error(Action action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

std::vector<TokenId> best(const PieceTrie& trie, std::string_view text, ViterbiScratch& scratch) {
    const auto view = encode_viterbi(trie, text, scratch);
    return {view.begin(), view.end()};
}

void test_trie() {
    const PieceTrie trie({{"<0xFF>", -2}, {"<0x61>", 0}, {"a", -3}, {"abcd", -4},
                          {"abc", -5}, {"bc", -6}, {"<0x00>", -7}}, -12);
    CHECK(trie.size() == 260);
    CHECK(trie.max_piece_length() == 4);
    CHECK(trie.byte_id(255) == 0);
    CHECK(trie.byte_id('a') == 1);
    CHECK(trie.byte_id(0) == 6);
    CHECK(trie.byte_id(1) == 7);
    CHECK(trie.piece(trie.byte_id(10)).text == "<0x0A>");
    CHECK(trie.decode(std::array<TokenId, 3>{6, 1, 0}) == "\0a\xff"s);

    const auto matches = [&](std::size_t offset) {
        std::vector<TokenId> ids;
        const std::string_view text = "!abcd\xff";
        trie.for_each_match(text, offset, [&](Match m) {
            CHECK(m.score == trie.piece(m.id).score);
            CHECK(trie.decode(std::array{m.id}) == text.substr(offset, m.length));
            ids.push_back(m.id);
        });
        return ids;
    };
    CHECK(matches(0) == std::vector<TokenId>{trie.byte_id('!')});
    CHECK(matches(1) == (std::vector<TokenId>{2, 4, 3}));
    CHECK(matches(2) == (std::vector<TokenId>{trie.byte_id('b'), 5}));
    CHECK(matches(5) == std::vector<TokenId>{0});
    CHECK(matches(6).empty());
    CHECK(matches(999).empty());
    CHECK(trie.piece(trie.byte_id('b')).score == -12);

    // Force 256 distinct children, including NUL and bytes above 127.
    std::vector<Piece> pieces;
    for (unsigned i = 0; i < 256; ++i) {
        pieces.push_back({"x"s + static_cast<char>(255 - i), -1});
    }
    const PieceTrie wide(std::move(pieces));
    ViterbiScratch scratch;
    expect_error<std::length_error>([&] { (void)encode_viterbi(wide, "a", scratch); });
    scratch.reserve(2);
    scratch.reserve(1);
    CHECK(scratch.capacity() == 2);
    for (TokenId i = 0; i < 256; ++i) {
        CHECK(best(wide, wide.piece(i).text, scratch) == std::vector<TokenId>{i});
    }
    expect_error<std::out_of_range>([&] { (void)trie.decode(std::array<TokenId, 1>{260}); });
    expect_error<std::invalid_argument>([] { PieceTrie invalid({{"", 0}}); });
    expect_error<std::invalid_argument>([] { PieceTrie invalid({{"ab", -1}, {"ab", -2}}); });
    expect_error<std::invalid_argument>([] { PieceTrie invalid({{"<0x12>", 1}, {"<0x12>", 2}}); });
    expect_error<std::invalid_argument>([] {
        PieceTrie invalid({{"a", std::numeric_limits<float>::quiet_NaN()}});
    });
    expect_error<std::invalid_argument>([] { PieceTrie invalid({}, -INFINITY); });
}

// Independent enumeration scans the original vocabulary without using trie lookup or DP.
void enumerate(const std::vector<Piece>& vocab, const PieceTrie& trie, std::string_view suffix,
               std::vector<TokenId>& path, double score, std::vector<Segmentation>& paths) {
    if (suffix.empty()) {
        paths.push_back({path, score});
        return;
    }
    const auto visit = [&](TokenId id, std::size_t length) {
        path.push_back(id);
        enumerate(vocab, trie, suffix.substr(length), path, score + trie.piece(id).score, paths);
        path.pop_back();
    };
    bool single = false;
    for (TokenId id = 0; id < vocab.size(); ++id) {
        const auto& piece = vocab[id];
        if (suffix.starts_with(piece.text)) {
            single |= piece.text.size() == 1;
            visit(id, piece.text.size());
        }
    }
    if (!single) {
        visit(trie.byte_id(static_cast<unsigned char>(suffix.front())), 1);
    }
}

void test_optimality() {
    ViterbiScratch scratch(32);
    const PieceTrie greedy({{"ab", -1}, {"a", -2}, {"bc", -1}, {"c", -9}});
    CHECK(best(greedy, "abc", scratch) == (std::vector<TokenId>{1, 2}));
    const PieceTrie tied({{"aa", -2}, {"a", -1}});
    CHECK(best(tied, "aaa", scratch) == (std::vector<TokenId>{1, 0}));
    CHECK(encode_nbest(tied, "aaa", 0).empty());

    for (bool ties : {false, true}) {
        std::vector<Piece> vocab{{"a", -0.75F}, {"aa", -1}, {"ba", -1.25F}, {"aaa", -2.25F},
                                 {"bab", -2}, {"bb", -1.5F}, {"ab", -2}, {"aba", -3}};
        if (ties) {
            for (auto& piece : vocab) {
                piece.score = -static_cast<float>(piece.text.size());
            }
        }
        const PieceTrie trie(vocab, ties ? -1.0F : -1.5F);
        const auto length = [&](TokenId id) {
            return id < vocab.size() ? vocab[id].text.size() : std::size_t{1};
        };
        const auto order = [&](const Segmentation& a, const Segmentation& b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            return std::lexicographical_compare(a.ids.rbegin(), a.ids.rend(),
                                                b.ids.rbegin(), b.ids.rend(),
                                                [&](auto x, auto y) { return length(x) > length(y); });
        };
        // Bits below the leading one encode every binary string of length 0..8.
        for (unsigned bits = 1; bits < 512; ++bits) {
            std::string input;
            for (auto b = bits; b > 1; b >>= 1) {
                input += b % 2 == 0 ? 'a' : 'b';
            }
            std::vector<Segmentation> all;
            std::vector<TokenId> path;
            enumerate(vocab, trie, input, path, 0, all);
            std::sort(all.begin(), all.end(), order);
            CHECK(best(trie, input, scratch) == all.front().ids);
            for (const auto limit : {all.size() + 1, std::size_t{1 + bits % 7}}) {
                const auto ranked = encode_nbest(trie, input, limit);
                CHECK(ranked.size() == std::min(limit, all.size()));
                for (std::size_t i = 0; i < ranked.size(); ++i) {
                    CHECK(ranked[i].ids == all[i].ids);
                    CHECK(ranked[i].score == all[i].score);
                }
            }
        }
    }
}

void test_roundtrip() {
    const PieceTrie trie({{"hello", -1}, {" ", -2}, {"世界", -3}, {"東京", -2},
                          {"🌊", -1}, {"👩‍💻", -2}, {"x\0y"s, -3}, {"\xff\xfe", -4}});
    const PieceTrie bytes;
    std::string binary;
    for (unsigned b = 0; b < 256; ++b) {
        binary.push_back(static_cast<char>(b));
    }
    CHECK(bytes.size() == 256);
    CHECK(bytes.max_piece_length() == 1);
    const std::vector<std::string> inputs{
        "", "hello, world!\r\n", "hello 世界 東京 中文", "🌊👩‍💻😃", "é != é", "\0x\0y\0"s,
        "\xff\xfe\x80\xc0\xaf\xed\xa0\x80\xf5\xe2\x82", "<0xAB><0x00>", binary};
    ViterbiScratch scratch(binary.size());
    std::mt19937_64 rng(17);
    for (const auto* model : {&trie, &bytes}) {
        for (const auto& input : inputs) {
            const auto ids = encode_viterbi(*model, input, scratch);
            CHECK(model->decode(ids) == input);
            CHECK(model->decode(encode_sample(*model, input, rng)) == input);
            CHECK(model->decode(encode_sample(*model, input, rng, 0.5, 4)) == input);
            if (model == &bytes) {
                CHECK(ids.size() == input.size());
                for (std::size_t i = 0; i < input.size(); ++i) {
                    CHECK(ids[i] == static_cast<unsigned char>(input[i]));
                }
            }
        }
    }
    CHECK(best(trie, "hello 世界🌊👩‍💻", scratch) == (std::vector<TokenId>{0, 1, 2, 4, 5}));
}

void test_sampling() {
    const PieceTrie trie({{"a", -2}, {"aa", -3}, {"aaa", -4}});
    std::mt19937_64 a(789), b(789);
    for (std::size_t i = 0; i < 500; ++i) {
        const auto first = encode_sample(trie, "aaaaaaa", a, 0.25, i % 6);
        const auto second = encode_sample(trie, "aaaaaaa", b, 0.25, i % 6);
        CHECK(first == second);
    }
    ViterbiScratch scratch(2048);
    const auto optimum = best(trie, "aaaaaa", scratch);
    CHECK(optimum == (std::vector<TokenId>{2, 2}));
    for (double alpha : {1000.0, std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::infinity()}) {
        for (std::size_t limit : {0U, 1U, 5U}) {
            for (int i = 0; i < 100; ++i) {
                CHECK(encode_sample(trie, "aaaaaa", a, alpha, limit) == optimum);
            }
        }
    }
    CHECK(encode_sample(trie, "aaaa", a, INFINITY) == best(trie, "aaaa", scratch));
    CHECK(encode_sample(trie, "aaaa", a, 0, 1) == best(trie, "aaaa", scratch));
    expect_error<std::invalid_argument>([&] { (void)encode_sample(trie, "a", a, -1); });
    expect_error<std::invalid_argument>([&] {
        (void)encode_sample(trie, "a", a, std::numeric_limits<double>::quiet_NaN());
    });

    // Four paths have scores -4, -5, -5, -6. The "aa" prefix itself has two paths.
    const std::array<std::vector<TokenId>, 4> paths{{{2}, {0, 1}, {1, 0}, {0, 0, 0}}};
    const auto histogram = [&](double alpha, std::size_t limit, std::array<double, 4> expected) {
        constexpr unsigned draws = 24000;
        std::array<unsigned, 4> counts{};
        for (unsigned i = 0; i < draws; ++i) {
            const auto ids = encode_sample(trie, "aaa", a, alpha, limit);
            const auto found = std::find(paths.begin(), paths.end(), ids);
            CHECK(found != paths.end());
            ++counts[static_cast<std::size_t>(found - paths.begin())];
        }
        for (std::size_t i = 0; i < counts.size(); ++i) {
            CHECK(std::abs(static_cast<double>(counts[i]) / draws - expected[i]) < 0.02);
            if (expected[i] == 0) {
                CHECK(counts[i] == 0);
            }
        }
    };
    histogram(0, 0, {0.25, 0.25, 0.25, 0.25});
    histogram(std::log(2.0), 0, {4.0 / 9, 2.0 / 9, 2.0 / 9, 1.0 / 9});
    histogram(std::log(2.0), 2, {2.0 / 3, 1.0 / 3, 0, 0});

    const std::string long_text(2048, 'a');
    CHECK(trie.decode(encode_sample(trie, long_text, a, 0.0)) == long_text);
    const PieceTrie small_probs({{"a", -1000}, {"aa", -1900}});
    CHECK(encode_sample(small_probs, long_text, a, 1000) == best(small_probs, long_text, scratch));
}

void test_fuzz() {
    const PieceTrie trie({{"a", -1}, {"b", -2}, {"ab", -2}, {"abc", -3}, {"aa", -2},
                          {"aba", -2}, {"\0a"s, -2}, {"a\xff", -3}, {"\x80\x80", -1},
                          {"🌊", -1}, {"世", -2}, {"世界", -2}, {" ", -1}, {" a", -1}});
    std::mt19937_64 inputs(4901), rng(914);
    ViterbiScratch scratch(256);
    for (unsigned i = 0; i < 5000; ++i) {
        std::string input;
        const auto length = inputs() % 97;
        while (input.size() < length) {
            if (i % 3 == 0 || inputs() % 4 == 0) {
                input += static_cast<char>(inputs() & 255U);
            } else if (i % 3 == 1) {
                input += "aabc "[inputs() % 5];
            } else {
                input += trie.piece(static_cast<TokenId>(inputs() % 14)).text;
            }
        }
        const auto ids = encode_viterbi(trie, input, scratch);
        CHECK(ids.size() <= input.size());
        CHECK(trie.decode(ids) == input);
        const double alpha = static_cast<double>(i % 16) / 4;
        CHECK(trie.decode(encode_sample(trie, input, rng, alpha)) == input);
        if (i % 25 == 0) {
            const auto ranked = encode_nbest(trie, input, 4);
            CHECK(std::equal(ids.begin(), ids.end(), ranked[0].ids.begin(), ranked[0].ids.end()));
            for (const auto& result : ranked) {
                CHECK(trie.decode(result.ids) == input);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "trie") test_trie();
        else if (suite == "optimality") test_optimality();
        else if (suite == "roundtrip") test_roundtrip();
        else if (suite == "sampling") test_sampling();
        else if (suite == "fuzz") test_fuzz();
        else throw std::invalid_argument("unknown test suite");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
