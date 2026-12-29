#include "test_common.hpp"

#include <map>
#include <random>
#include <set>

namespace test {

// An uncompressed oracle. Each full prefix has its own timestamp. Restrict
// admissions to one new page so that the two LRUs have identical granularity.
class Oracle {
    struct Page {
        bool ram;
        unsigned stamp;
    };
    std::map<Key, Page> pages;
    unsigned tick = 0;
    static constexpr std::size_t ram_budget = 8, disk_budget = 11;

    std::size_t count(bool ram) const {
        std::size_t total = 0;
        for (const auto& item : pages) total += item.second.ram == ram;
        return total;
    }

    auto victim(bool ram, const Key& protected_path) {
        auto choice = pages.end();
        std::set<Key> parents;
        for (const auto& [path, page] : pages) {
            if (page.ram == ram) parents.emplace(path.begin(), path.end() - 1);
        }
        for (auto it = pages.begin(); it != pages.end(); ++it) {
            const auto& key = it->first;
            const auto& page = it->second;
            if (page.ram != ram || parents.contains(key)) continue;
            if (key.size() <= protected_path.size() &&
                std::equal(key.begin(), key.end(), protected_path.begin())) continue;
            if (choice == pages.end() || page.stamp < choice->second.stamp) choice = it;
        }
        CHECK(choice != pages.end());
        return choice;
    }

    void trim(const Key& key) {
        while (this->count(true) > ram_budget)
            this->victim(true, key)->second = {false, ++tick};
        while (this->count(false) > disk_budget)
            pages.erase(this->victim(false, key));
    }

public:
    prefill::Match lookup(const Key& key, bool touch) {
        prefill::Match match;
        Key path;
        for (auto token : key) {
            path.push_back(token);
            auto it = pages.find(path);
            if (it == pages.end()) break;
            if (touch) it->second.stamp = ++tick;
            if (it->second.ram) ++match.ram_hit_tokens;
            else ++match.disk_hit_tokens;
        }
        match.miss_tokens = key.size() - match.hits();
        return match;
    }

    void insert(const Key& key) {
        auto match = this->lookup(key, true);
        if (!match.miss_tokens) return;
        CHECK(match.miss_tokens == 1);
        pages.emplace(key, Page{!match.disk_hit_tokens && key.size() <= ram_budget, ++tick});
        this->trim(key);
    }

    std::size_t promote(const Key& key) {
        auto match = this->lookup(key, true);
        const auto target = std::min(match.hits(), ram_budget);
        for (auto i = match.ram_hit_tokens; i < target; ++i) {
            Key path(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(i + 1));
            pages.at(path) = {true, ++tick};
        }
        this->trim(key);
        return target;
    }
};

} // namespace test

int main() {
    using namespace prefill;
    std::mt19937 random(98765);
    test::TempSlab temp;
    RadixPrefixCache cache({8, 11, temp.path});
    test::Oracle oracle;
    std::array<test::Key, 12> paths;
    for (Token i = 0; i < paths.size(); ++i)
        paths[i] = {i / 4, i / 2, i, i + 20, i + 30, i + 40};
    for (unsigned i = 0; i < 4000; ++i) {
        auto key = paths[random() % paths.size()];
        if (i % 7 == 0) key.resize(1 + random() % key.size());
        if (i % 5 == 0) {
            CHECK(cache.promote(key) == oracle.promote(key));
        } else if (i % 5 == 1) {
            CHECK(cache.match(key) == oracle.lookup(key, true));
        } else {
            auto match = oracle.lookup(key, false);
            key.resize(std::min(key.size(), match.hits() + 1));
            oracle.insert(key);
            CHECK(cache.insert(key) == key.size());
        }
        for (const auto& path : paths) {
            auto match = oracle.lookup(path, false);
            for (std::size_t j = 1; j <= path.size(); ++j) {
                auto expected = j <= match.ram_hit_tokens ? Residency::InRam
                              : j <= match.hits() ? Residency::OnDisk : Residency::Evicted;
                CHECK(cache.residency(Tokens(path).first(j)) == expected);
            }
        }
        CHECK(cache.check_invariants());
    }

    // With no pressure, arbitrary compressed edges must match a flat prefix set.
    RadixPrefixCache large({50000, 0, {}});
    std::set<test::Key> keys;
    for (int i = 0; i < 2000; ++i) {
        test::Key query(1 + random() % 22);
        for (auto& t : query) t = random() % 4;
        std::size_t hits = 0;
        test::Key path;
        for (auto token : query) {
            path.push_back(token);
            hits += keys.contains(path);
            keys.insert(path);
        }
        CHECK(large.match(query) == Match{hits, 0, query.size() - hits});
        CHECK(large.insert(query) == query.size());
    }
    CHECK(large.stats().ram_pages == keys.size());
    CHECK(large.check_invariants());
}
