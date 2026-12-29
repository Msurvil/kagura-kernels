// SPDX-License-Identifier: MIT
#include <adaptive_radix_trie/art_map.hpp>
#include "check.hpp"

#include <array>
#include <map>
#include <stdexcept>
#include <type_traits>

namespace {
using Tree = art::ArtMap<std::uint64_t>;
using Ref = std::map<std::string, std::uint64_t>;
using namespace std::string_literals;

static_assert(std::is_same_v<decltype(std::declval<const Tree&>().find("")), const std::uint64_t*>);
static_assert(!std::is_copy_constructible_v<Tree> && std::is_nothrow_move_constructible_v<Tree>);

void check_scan(const Tree& tree, const Ref& ref, std::string_view prefix = {}) {
    auto it = ref.lower_bound(std::string(prefix));
    tree.for_each_with_prefix(prefix, [&](std::string_view k, const std::uint64_t& v) {
        CHECK(it != ref.end());
        CHECK(k.starts_with(prefix));
        CHECK(k == it->first && v == it->second);
        CHECK(tree.find(k) == &v);
        ++it;
    });
    CHECK(it == ref.end() || !it->first.starts_with(prefix));
}

void transitions(bool terminal) {
    const std::string stem(100, 's');
    auto make_key = [&](unsigned i) {
        // Visit every byte in a permutation. Zero arrives after the first Node16.
        return stem + static_cast<char>((i * 53 + 1) % 256);
    };
    Tree tree;
    Ref ref;
    if (terminal) {
        tree.insert(stem, 999u);
        ref.emplace(stem, 999u);
    }
    Tree single;
    single.insert("", 0u);
    const auto leaf_bytes = single.memory_bytes() - sizeof(Tree);
    std::array<std::size_t, 257> memory{};
    memory[0] = tree.memory_bytes();
    for (unsigned i = 0; i < 256; ++i) {
        const auto key = make_key(i);
        CHECK(tree.insert(key, i));
        ref.emplace(key, i);
        CHECK(tree.verify_invariants() && tree.size() == ref.size());
        memory[i + 1] = tree.memory_bytes();
        if (i >= 2) {
            const auto delta = memory[i + 1] - memory[i];
            if (i == 4 || i == 16 || i == 48) CHECK(delta > leaf_bytes);
            else CHECK(delta == leaf_bytes);
        }
        if (i >= 4 && i < 16) CHECK(!tree.find(stem + '\0'));
        check_scan(tree, ref, stem);
    }
    CHECK(!tree.insert(make_key(17), 1337u));
    ref[make_key(17)] = 1337;
    check_scan(tree, ref);
    for (unsigned i = 0; i < 256; ++i) {
        const auto key = make_key((i * 29 + 7) % 256);
        CHECK(tree.erase(key) && !tree.erase(key));
        ref.erase(key);
        CHECK(!tree.find(key));
        CHECK(tree.verify_invariants() && tree.size() == ref.size());
        CHECK(tree.memory_bytes() == memory[255 - i]);
        check_scan(tree, ref);
    }
    if (terminal) CHECK(tree.erase(stem));
    CHECK(tree.memory_bytes() == sizeof(Tree));
}

void expect_match(const Tree& t, std::string_view query, std::string_view expected) {
    std::size_t n = 999;
    auto* result = t.longest_prefix_match(query, &n);
    CHECK(result && result == t.find(expected));
    CHECK(n == expected.size() && query.substr(0, n) == expected);
}

void prefixes() {
    Tree t;
    std::size_t length = 7;
    CHECK(!t.find("") && !t.erase("") && !t.longest_prefix_match("abc", &length));
    CHECK(length == 0 && t.verify_invariants());
    check_scan(t, {});
    const Ref keys{{"", 1}, {"a", 2}, {"ab", 3}, {"abcd", 4}, {"abcde", 5},
                   {"ab\0"s, 6}, {"ab\0\xff"s, 7}, {"\x80"s, 8}, {"\0\0"s, 9}};
    for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        CHECK(t.insert(it->first, it->second));
        CHECK(t.verify_invariants());
    }
    CHECK(!t.erase("abc") && !t.find("abc") && !t.find("abcdef"));
    for (const auto& [k, v] : keys) {
        CHECK(t.find(k) && *t.find(k) == v);
        expect_match(t, k, k);
        for (std::size_t i = 0; i <= k.size(); ++i) check_scan(t, keys, k.substr(0, i));
    }
    check_scan(t, keys, "x");
    expect_match(t, "abcdef", "abcde");
    expect_match(t, "abcZ", "ab");
    expect_match(t, "ab\0\xffx"s, "ab\0\xff"s);
    expect_match(t, "z", "");
    CHECK(!t.insert("ab", 222u) && *t.find("ab") == 222);
    CHECK(!t.insert("", 11u) && *t.longest_prefix_match("z") == 11);
    CHECK(t.erase("") && !t.longest_prefix_match("z"));
    CHECK(t.erase("ab"));
    expect_match(t, "abc", "a");
    CHECK(t.erase("abcd"));
    expect_match(t, "abcde!", "abcde");
    CHECK(!t.find("abcd") && t.verify_invariants());
}

void compressed_paths() {
    for (unsigned n : {0u, 1u, 15u, 16u, 17u, 65u, 1024u}) {
        const std::string stem(n, '\0');
        const auto a = stem + "apple" + std::string(90, 'A');
        const auto b = stem + "banana" + std::string(85, 'B');
        Tree t;
        CHECK(t.insert(a, 1u));
        const auto original = t.memory_bytes();
        auto* stable = t.find(a);
        CHECK(t.insert(b, 2u));
        CHECK(t.insert(stem, 3u));
        CHECK(t.insert(a + "suffix", 4u));
        CHECK(t.verify_invariants());
        Ref expected{{a, 1}, {b, 2}, {stem, 3}, {a + "suffix", 4}};
        check_scan(t, expected, stem.substr(0, n / 2));
        check_scan(t, expected, stem + "app");
        check_scan(t, expected, stem + "apt");
        check_scan(t, expected, a + "su");
        expect_match(t, stem + "apple", stem);
        expect_match(t, a + "suffix?", a + "suffix");
        CHECK(t.erase(b) && t.erase(stem) && t.erase(a + "suffix"));
        CHECK(t.find(a) == stable && t.verify_invariants() && t.memory_bytes() == original);
        CHECK(t.insert(stem, 5u) && t.erase(a) && *t.find(stem) == 5);
        CHECK(t.verify_invariants());
    }
}

// Split inside a long internal prefix, with a branching subtree on both
// sides of the split. Erasing the new keys must recover the original layout.
void nested_split() {
    const std::string stem(200, 'q');
    const auto shorter = stem.substr(0, 80);
    const auto sibling = shorter + "z" + std::string(70, 's');
    Tree tree;
    tree.insert(stem + "a", 1u);
    tree.insert(stem + "b", 2u);
    const auto baseline = tree.memory_bytes();
    tree.insert(sibling + "c", 3u);
    tree.insert(sibling + "d", 4u);
    tree.insert(shorter, 5u);
    CHECK(tree.verify_invariants());
    expect_match(tree, stem + "x", shorter);
    check_scan(tree, {{stem + "a", 1}, {stem + "b", 2}, {sibling + "c", 3},
                      {sibling + "d", 4}, {shorter, 5}}, shorter);
    CHECK(tree.erase(sibling + "d") && tree.erase(sibling + "c"));
    CHECK(tree.verify_invariants() && tree.erase(shorter));
    CHECK(tree.memory_bytes() == baseline && tree.verify_invariants());
    CHECK(*tree.find(stem + "a") == 1 && *tree.find(stem + "b") == 2);
}

struct Tracked {
    inline static int live = 0;
    explicit Tracked(int x) {
        if (x < 0) throw std::runtime_error("constructor");
        ++live;
    }
    Tracked(const Tracked&) = delete;
    ~Tracked() { --live; }
};

void ownership() {
    art::ArtMap<std::unique_ptr<int>> t;
    t.insert("abcdef", std::make_unique<int>(42));
    t.insert("abc", std::make_unique<int>(20));
    auto second = std::move(t);
    CHECK(t.empty());
    CHECK(**second.find("abcdef") == 42);
    t = {};
    t.insert("discard", std::make_unique<int>(9));
    t = std::move(second);
    CHECK(second.empty());
    CHECK(t.verify_invariants() && **t.find("abc") == 20);
    {
        art::ArtMap<Tracked> values;
        const std::string long_key(100, 'x');
        values.insert(long_key, 1);
        for (const auto& key : {long_key, long_key.substr(0, 50), long_key + "y", "a" + long_key}) {
            try {
                values.insert(key, -1);
                CHECK(false);
            } catch (const std::runtime_error&) {}
            CHECK(values.size() == 1 && values.find(long_key) && values.verify_invariants());
            CHECK(Tracked::live == 1);
        }
        values.insert("", 1);
        values.insert(long_key, 2);
        CHECK(Tracked::live == 2 && values.erase(long_key));
        CHECK(Tracked::live == 1);
    }
    CHECK(Tracked::live == 0);
}

void deep_chain() {
    Tree t;
    std::string key(6000, 'a');
    for (auto n = key.size(); n > 0; --n) t.insert(std::string_view(key).substr(0, n), n);
    CHECK(t.verify_invariants() && *t.find(key) == key.size());
    std::size_t seen = 0;
    t.for_each_with_prefix({}, [&](std::string_view k, std::uint64_t v) {
        ++seen;
        CHECK(k.size() == seen && v == seen);
    });
    CHECK(seen == key.size());
}
} // namespace

int main() {
    transitions(false);
    transitions(true);
    prefixes();
    compressed_paths();
    nested_split();
    ownership();
    deep_chain();
    std::cout << "All unit checks passed\n";
}
