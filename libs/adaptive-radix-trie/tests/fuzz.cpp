// SPDX-License-Identifier: MIT
#include <adaptive_radix_trie/art_map.hpp>
#include "check.hpp"

#include <chrono>
#include <map>
#include <random>

namespace {
using Ref = std::map<std::string, std::uint64_t>;
using Tree = art::ArtMap<std::uint64_t>;

std::string make_key(std::mt19937_64& rng) {
    std::string s;
    const auto group = rng() % 6;
    if (group == 0) s.assign(90, 'p');
    if (group == 1) s = "layer." + std::to_string(rng() % 32) + ".";
    if (group == 2) return std::string(1, static_cast<char>(rng() % 256));
    const auto n = rng() % 22;
    for (std::size_t i = 0; i < n; ++i) s.push_back(static_cast<char>(rng() % (group == 3 ? 4 : 256)));
    return s;
}

void compare_find(const Tree& tree, const Ref& ref, const std::string& key) {
    auto* actual = tree.find(key);
    auto it = ref.find(key);
    CHECK((actual != nullptr) == (it != ref.end()));
    if (actual) CHECK(*actual == it->second);
}

void compare_match(const Tree& tree, const Ref& ref, std::string query) {
    std::size_t length = query.size() + 1;
    auto* actual = tree.longest_prefix_match(query, &length);
    while (true) {
        if (auto it = ref.find(query); it != ref.end()) {
            CHECK(actual && *actual == it->second && length == query.size());
            return;
        }
        if (query.empty()) break;
        query.pop_back();
    }
    CHECK(!actual && length == 0);
}

void compare_scan(const Tree& tree, const Ref& ref, const std::string& prefix) {
    auto it = ref.lower_bound(prefix);
    tree.for_each_with_prefix(prefix, [&](std::string_view k, std::uint64_t v) {
        CHECK(it != ref.end() && k.starts_with(prefix));
        CHECK(it->first == k && it->second == v);
        ++it;
    });
    CHECK(it == ref.end() || !it->first.starts_with(prefix));
}
} // namespace

int main() {
    const auto start = std::chrono::steady_clock::now();
    constexpr unsigned operations = 50000;
    std::mt19937_64 rng(0x415254);
    Tree tree;
    Ref ref;
    std::vector<std::string> pool;
    for (int i = 0; i < 4096; ++i) pool.push_back(make_key(rng));
    for (unsigned i = 0; i < operations; ++i) {
        auto key = pool[rng() % pool.size()];
        if (rng() % 10 == 0) key = make_key(rng);
        if (rng() % 8 == 0) key.resize(rng() % (key.size() + 1));
        auto op = rng() % 100;
        if (op < 38) {
            const auto value = rng();
            const bool added = ref.insert_or_assign(key, value).second;
            CHECK(tree.insert(key, value) == added);
        } else if (op < 60) {
            CHECK(tree.erase(key) == (ref.erase(key) != 0));
        } else if (op < 75) {
            compare_find(tree, ref, key);
        } else if (op < 90) {
            if (rng() % 2) key += make_key(rng);
            compare_match(tree, ref, key);
        } else {
            key.resize(rng() % (key.size() + 1));
            compare_scan(tree, ref, key);
        }
        CHECK(tree.size() == ref.size());
        compare_find(tree, ref, key);
        if (i % 2000 == 0 || i + 1 == operations) {
            CHECK(tree.verify_invariants());
            compare_scan(tree, ref, "");
        }
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << operations << " operations, " << ref.size() << " remaining keys, "
              << elapsed.count() << " seconds\n";
}
