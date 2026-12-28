// SPDX-License-Identifier: MIT
#include "bpe_fast_trie.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

std::size_t allocation_count() noexcept;

namespace {
using namespace bpe;
using Ids = std::vector<TokenId>;
using namespace std::string_literals;

#define CHECK(condition) do { if (!(condition)) { \
    throw std::runtime_error("line " + std::to_string(__LINE__) + " failed: " #condition); \
} } while (false)

template <class Exception, class Function>
void throws(Function f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

struct Model {
    std::deque<std::string> storage;
    std::vector<Token> tokens;
    std::vector<Merge> merges;

    explicit Model(unsigned int mask = 0) {
        for (unsigned int i = 0; i < 256; ++i) {
            add(std::string(1, static_cast<char>(i ^ mask)));
        }
    }

    TokenId add(std::string bytes, bool special = false) {
        storage.push_back(std::move(bytes));
        tokens.push_back({storage.back(), special});
        return static_cast<TokenId>(tokens.size() - 1);
    }

    TokenId id(std::string_view bytes) const {
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (!tokens[i].special && tokens[i].bytes == bytes) {
                return static_cast<TokenId>(i);
            }
        }
        throw std::runtime_error("unknown test token");
    }

    TokenId merge(TokenId left, TokenId right, std::uint32_t rank) {
        std::string bytes(tokens.at(static_cast<std::size_t>(left)).bytes);
        bytes += tokens.at(static_cast<std::size_t>(right)).bytes;
        const auto result = add(std::move(bytes));
        merges.push_back({left, right, result, rank});
        return result;
    }

    Tokenizer build() const { return Tokenizer(tokens, merges); }
};

// Deliberately independent of the production trie, heap and pair hash.
// A dense matrix is practical for these small test vocabularies.
class Reference {
    struct Pair {
        TokenId result = -1;
        std::uint32_t rank = 0;
    };
    std::array<TokenId, 256> single_{};
    std::vector<std::pair<std::string_view, TokenId>> specials_;
    std::size_t width_;
    std::vector<Pair> pairs_;

    std::size_t key(TokenId a, TokenId b) const {
        return static_cast<std::size_t>(a) * width_ + static_cast<std::size_t>(b);
    }

public:
    explicit Reference(const Model& model)
        : width_(model.tokens.size()), pairs_(width_ * width_) {
        for (std::size_t i = 0; i < width_; ++i) {
            const auto [bytes, special] = model.tokens[i];
            if (special) {
                specials_.emplace_back(bytes, static_cast<TokenId>(i));
            } else if (bytes.size() == 1) {
                single_[static_cast<unsigned char>(bytes.front())] = static_cast<TokenId>(i);
            }
        }
        for (auto m : model.merges) {
            pairs_[key(m.left, m.right)] = {m.result, m.rank};
        }
    }

    void encode(std::string_view input, Ids& ids) const {
        ids.clear();
        while (!input.empty()) {
            TokenId id = single_[static_cast<unsigned char>(input.front())];
            std::size_t longest = 0;
            for (auto [bytes, special] : specials_) {
                if (bytes.size() > longest && input.starts_with(bytes)) {
                    id = special;
                    longest = bytes.size();
                }
            }
            ids.push_back(id);
            input.remove_prefix(longest ? longest : 1);
        }
        for (;;) {
            Pair best;
            std::size_t where = 0;
            for (std::size_t i = 1; i < ids.size(); ++i) {
                const auto pair = pairs_[key(ids[i - 1], ids[i])];
                if (pair.result >= 0 && (best.result < 0 || pair.rank < best.rank)) {
                    best = pair;
                    where = i;
                }
            }
            if (best.result < 0) {
                return;
            }
            ids[where - 1] = best.result;
            ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(where));
        }
    }
};

void test_model() {
    const auto owned = [] {
        Model model(255);
        model.add("a\0\xff"s);
        model.add("a\0\xff"s, true);
        return model.build();
    }();
    CHECK(owned.vocab_size() == 258);
    CHECK(owned.bytes(256) == "a\0\xff"s);
    CHECK(owned.piece_id("a\0\xff"s) == 256);
    CHECK(owned.piece_id("a\0"s) == -1);
    CHECK(owned.piece_id("") == -1);
    CHECK(!owned.is_special(256) && owned.is_special(257));
    throws<std::out_of_range>([&] { (void)owned.bytes(-1); });
    throws<std::out_of_range>([&] { (void)owned.is_special(258); });
    for (unsigned int i = 0; i < 256; ++i) {
        CHECK(owned.piece_id(std::string(1, static_cast<char>(i))) ==
              static_cast<TokenId>(255 - i));
    }

    Model model;
    model.tokens.pop_back();
    throws<std::invalid_argument>([&] { model.build(); });
    model.add("\xff");
    for (const auto& bad : {""s, "a"s}) {
        model.add(bad);
        throws<std::invalid_argument>([&] { model.build(); });
        model.tokens.pop_back();
    }
    const auto sp = model.add("ab", true);
    model.add("ab", true);
    throws<std::invalid_argument>([&] { model.build(); });
    model.tokens.pop_back();
    const auto ab = model.add("ab");
    for (auto bad : {Merge{-1, 'b', ab, 0}, Merge{'a', 'b', 999, 0},
                     Merge{'b', 'a', ab, 0}, Merge{'a', 'b', sp, 0},
                     Merge{sp, 'b', ab, 0}}) {
        model.merges = {bad};
        throws<std::invalid_argument>([&] { model.build(); });
    }
    model.merges = {{'a', 'b', ab, 1}, {'a', 'b', ab, 2}};
    throws<std::invalid_argument>([&] { model.build(); });
}

void test_encoder() {
    Model model;
    const auto aa = model.merge('a', 'a', UINT32_MAX);
    const auto ab = model.merge('a', 'b', 5);
    const auto bc = model.merge('b', 'c', 5);
    const auto cd = model.merge('c', 'd', 1);
    const auto abcd = model.merge(ab, cd, 0);
    const auto nul = model.merge(0, 0, 0);
    model.add("abc"); // Exists in the vocabulary but no rule produces it.
    const auto tokenizer = model.build();
    Scratch scratch;
    Ids ids{999};
    const auto check = [&](std::string_view input, Ids expected) {
        tokenizer.encode(input, ids, scratch);
        CHECK(ids == expected);
        std::string output = "old";
        tokenizer.decode_bytes(ids, output);
        CHECK(output == input);
    };
    check("", {});
    check("\xff", {255});
    check("\0\0\0"s, {nul, 0});
    check("aaaaa", {aa, aa, 'a'});
    check("abc", {ab, 'c'});
    check("bcd", {'b', cd});
    check("bcb", {bc, 'b'});
    check("abcdabcd", {abcd, abcd});

    Model reversed(255);
    const auto bytes_only = reversed.build();
    std::string binary;
    Ids expected;
    for (int i = 0; i < 256; ++i) {
        binary.push_back(static_cast<char>(i));
        expected.push_back(255 - i);
    }
    bytes_only.encode(binary, ids, scratch);
    CHECK(ids == expected);
    std::string roundtrip;
    bytes_only.decode_bytes(ids, roundtrip);
    CHECK(roundtrip == binary);
}

void test_specials() {
    Model model;
    const auto ab = model.merge('a', 'b', 1);
    model.merge('a', '<', 0);
    model.merge('>', 'b', 0);
    const auto short_id = model.add("<x>", true);
    const auto long_id = model.add("<x>!", true);
    const auto overlap = model.add("x>!!", true);
    const auto x = model.add("x", true);
    const auto binary = model.add("\0\xff"s, true);
    model.add("<x>!!?", true);
    const auto tokenizer = model.build();
    Scratch scratch;
    Ids ids;
    tokenizer.encode("a<x>b<x>!!abx>!!x\0\xff"s, ids, scratch);
    CHECK(ids == Ids({'a', short_id, 'b', long_id, '!', ab, overlap, x, binary}));
    std::string raw;
    tokenizer.decode_bytes(ids, raw);
    CHECK(raw == "a<x>b<x>!!abx>!!x\0\xff"s);
    tokenizer.decode_bytes(ids, raw, true);
    CHECK(raw == "ab!ab");
    tokenizer.encode("a<", ids, scratch);
    CHECK(ids == Ids({tokenizer.piece_id("a<")}));
    CHECK(tokenizer.piece_id("<x>") == -1);
}

void test_decoder() {
    Model model;
    const auto special = model.add("<s>", true);
    const auto first = model.add("ok\xe4\xb8");
    const auto middle = model.add("\xad\xf0\x9f");
    const auto last = model.add("\x98\x80!");
    const auto bad = model.add("\xe0\x9f\x80" "A"s);
    const auto emoji_prefix = model.add("\xf0\x9f");
    const auto emoji_suffix = model.add("\x98\x80");
    const auto tokenizer = model.build();
    StreamDecoder decoder(tokenizer);
    std::string text;
    const std::string replacement = "\xef\xbf\xbd";
    const std::string cjk = "\xe4\xb8\xad";
    const std::string emoji = "\xf0\x9f\x98\x80";

    decoder.push(first, text);
    CHECK(text == "ok");
    decoder.push(middle, text);
    CHECK(text == "ok" + cjk);
    decoder.push(last, text);
    CHECK(text == "ok" + cjk + emoji + "!");
    decoder.push(special, text);
    CHECK(text == "ok" + cjk + emoji + "!<s>");
    throws<std::out_of_range>([&] { decoder.push(-1, text); });

    for (const auto& parts : {Ids{emoji_prefix, emoji_suffix},
                              Ids{0xf0, 0x9f, emoji_suffix},
                              Ids{emoji_prefix, 0x98, 0x80}}) {
        text.clear();
        for (const auto part : parts) {
            CHECK(text.empty());
            decoder.push(part, text);
        }
        CHECK(text == emoji);
    }

    for (const auto& scalar : {"\xc2\x80"s, "\xdf\xbf"s, cjk, "\xe0\xa0\x80"s,
                               "\xed\x9f\xbf"s, "\xef\xbf\xbf"s, emoji,
                               "\xf0\x90\x80\x80"s, "\xf4\x8f\xbf\xbf"s}) {
        text.clear();
        for (std::size_t i = 0; i < scalar.size(); ++i) {
            CHECK(text.empty());
            decoder.push(static_cast<unsigned char>(scalar[i]), [&](std::string_view chunk) {
                CHECK(chunk == scalar);
                text += chunk;
            });
        }
        CHECK(text == scalar);
    }

    StreamDecoder skip(tokenizer, true);
    text.clear();
    skip.push(0xe4, text);
    skip.push(special, text);
    skip.push(0xb8, text);
    skip.push(0xad, text);
    CHECK(text == cjk);
    text.clear();
    decoder.push(0xf0, text);
    decoder.push(0x9f, text);
    decoder.push(0x98, text);
    CHECK(text.empty());
    decoder.flush(text);
    decoder.flush(text);
    CHECK(text == replacement);
    decoder.push(0xe1, text);
    decoder.reset();
    decoder.push('a', text);
    CHECK(text == replacement + "a");

    const auto malformed = [&](Ids input, const std::string& expected) {
        text.clear();
        for (const auto id : input) {
            decoder.push(id, text);
        }
        decoder.flush(text);
        CHECK(text == expected);
    };
    const auto two = replacement + replacement;
    const auto three = two + replacement;
    const auto four = two + two;
    malformed({0xc0, 0x80, 'a'}, two + "a");
    malformed({0xff, 0xfe, 0x80}, three);
    malformed({0xf5, 0x80, 0x80, 0x80}, four);
    malformed({0xe1, 0x80, 'a'}, replacement + "a");
    malformed({0xe2, 0xc2, 0xa2}, replacement + "\xc2\xa2");
    malformed({0xed, 0xa0, 0x80}, three);
    malformed({0xf4, 0x90, 0x80, 0x80}, four);
    malformed({0xf0, 0x8f, 0xbf, 0xbf}, four);
    malformed({bad}, three + "A");
    malformed({0xe2, special, 0x80}, replacement + "<s>" + replacement);
    malformed({'a', 0, 0xc2}, "a\0"s + replacement);
}

void test_fuzz() {
    std::mt19937 rng(0x57b9eU);
    Scratch scratch;
    Ids actual, expected;
    std::string raw, input;
    for (unsigned int variant = 0; variant < 4; ++variant) {
        Model model(variant * 85);
        // Every possible split of each 2-4 byte word has an independent
        // rank. This exercises ties, newly enabled lower ranks and overlaps.
        std::size_t words = 3;
        for (std::size_t len = 2; len <= 4; ++len) {
            words *= 3;
            for (std::size_t i = 0; i < words; ++i) {
                std::string word(len, 'a');
                auto v = i;
                for (char& c : word) {
                    c = static_cast<char>('a' + v % 3);
                    v /= 3;
                }
                const auto result = model.add(word);
                for (std::size_t p = 1; p < len; ++p) {
                    const auto rank = static_cast<std::uint32_t>(rng() % (1 + 7 * variant));
                    model.merges.push_back({model.id(word.substr(0, p)),
                                            model.id(word.substr(p)), result, rank});
                }
            }
        }
        model.add("<s>", true);
        model.add("<s>ab", true);
        model.add("\0b"s, true);
        if (variant == 3) {
            model.add("ab", true);
            model.add("abc", true);
        }
        const auto tokenizer = model.build();
        const Reference reference(model);
        for (const auto& token : model.tokens) {
            if (!token.special) {
                CHECK(tokenizer.piece_id(token.bytes) == model.id(token.bytes));
            }
        }
        for (int sample = 0; sample < 2500; ++sample) {
            input.clear();
            const auto length = rng() % 65;
            for (auto j = 0U; j < length; ++j) {
                const auto bits = rng();
                if (sample % 5 == 0) {
                    input.push_back(static_cast<char>(bits & 255U));
                } else if (sample % 2 == 0 && bits % 17 == 0) {
                    input += "<s>";
                } else if (sample % 2 == 0 && bits % 13 == 0) {
                    input.push_back('\0');
                } else {
                    input.push_back(static_cast<char>('a' + bits % 3));
                }
            }
            reference.encode(input, expected);
            tokenizer.encode(input, actual, scratch);
            CHECK(actual == expected);
            tokenizer.decode_bytes(actual, raw);
            CHECK(raw == input);
        }
    }
}

void test_allocations() {
    Model model;
    const auto aa = model.merge('a', 'a', 1);
    model.merge(aa, aa, 0);
    model.merge('b', 'a', 2);
    model.add("<s>", true);
    const auto tokenizer = model.build();
    std::string input;
    for (int i = 0; i < 256; ++i) {
        input += "baaaaaaaa<s>\xf0\x9f\x98\x80";
    }
    Scratch scratch;
    Ids ids;
    std::string bytes, text;
    scratch.reserve(input.size());
    ids.reserve(input.size());
    bytes.reserve(input.size());
    text.reserve(input.size());

    const auto before = allocation_count();
    CHECK(before > 0);
    for (int pass = 0; pass < 4; ++pass) {
        tokenizer.encode(input, ids, scratch);
        tokenizer.decode_bytes(ids, bytes);
        CHECK(bytes == input);
        StreamDecoder decoder(tokenizer);
        text.clear();
        for (auto id : ids) {
            decoder.push(id, text);
        }
        decoder.flush(text);
        CHECK(text == input);
        std::size_t emitted = 0;
        const auto sink = [&](std::string_view chunk) { emitted += chunk.size(); };
        decoder.push(0xff, sink);
        decoder.push(0xf0, sink);
        decoder.flush(sink);
        CHECK(emitted == 6);
    }
    CHECK(allocation_count() == before);
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "model") test_model();
        else if (suite == "encoder") test_encoder();
        else if (suite == "specials") test_specials();
        else if (suite == "decoder") test_decoder();
        else if (suite == "fuzz") test_fuzz();
        else if (suite == "allocations") test_allocations();
        else throw std::invalid_argument("unknown test suite");
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
