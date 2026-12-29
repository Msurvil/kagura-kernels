// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "wddm/graph_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr std::size_t capacity = 13;
constexpr std::size_t key_count = 37;
constexpr std::uint64_t initial_budget = 512;

constexpr wddm::GraphKey key(std::uint32_t id) {
    return {1U << (id % 4), 128U << (id / 4 % 4), 1ULL << (id / 16), id / 32};
}

struct Graph {
    std::uint32_t id;
    std::uint64_t bytes;
};

// Allocate real objects so leak detection also covers a missing destroy callback.
struct Ledger {
    std::array<Graph*, key_count> live{};
    std::vector<std::uint32_t> released;
    std::uint64_t bytes{};
    std::size_t created{};
    std::size_t destroyed{};

    Ledger() { released.reserve(capacity); }

    Graph* create(std::uint32_t id, std::uint64_t size, std::uint64_t budget) noexcept {
        CHECK(!live[id]);
        bytes += size;
        CHECK(bytes <= budget);
        ++created;
        live[id] = new Graph{id, size};
        return live[id];
    }

    static void destroy(void* context, wddm::GraphHandle handle) noexcept {
        auto& ledger = *static_cast<Ledger*>(context);
        auto* graph = static_cast<Graph*>(handle);
        CHECK(ledger.live[graph->id] == graph);
        ledger.live[graph->id] = nullptr;
        ledger.released.push_back(graph->id);
        ledger.bytes -= graph->bytes;
        ++ledger.destroyed;
        delete graph;
    }
};

// Independent linear model, oldest first. Recompute all totals from scratch.
struct Entry {
    std::uint32_t id;
    std::uint64_t bytes;
    bool pinned;
};

struct Model {
    std::vector<Entry> entries;
    std::vector<std::uint32_t> released;
    std::uint64_t budget = initial_budget;
    std::uint64_t hits{};
    std::uint64_t misses{};
    std::uint64_t evictions{};

    auto find(std::uint32_t id) {
        return std::find_if(entries.begin(), entries.end(),
                            [id](Entry entry) { return entry.id == id; });
    }

    std::uint64_t bytes(bool pinned_only = false) const {
        std::uint64_t sum = 0;
        for (const auto& entry : entries) {
            if (!pinned_only || entry.pinned) {
                sum += entry.bytes;
            }
        }
        return sum;
    }

    void evict() {
        const auto victim = std::find_if(entries.begin(), entries.end(),
                                         [](Entry entry) { return !entry.pinned; });
        CHECK(victim != entries.end());
        released.push_back(victim->id);
        entries.erase(victim);
        ++evictions;
    }

    bool request(std::uint32_t id) {
        const auto it = find(id);
        if (it == entries.end()) {
            ++misses;
            return false;
        }
        ++hits;
        std::rotate(it, it + 1, entries.end());
        return true;
    }

    bool admit(Entry entry, bool factory_success) {
        if (bytes(true) + entry.bytes > budget ||
            (entries.size() == capacity && std::all_of(entries.begin(), entries.end(),
                                                       [](Entry e) { return e.pinned; }))) {
            return false;
        }
        while (entries.size() == capacity || bytes() + entry.bytes > budget) {
            evict();
        }
        if (factory_success) {
            entries.push_back(entry);
        }
        return true;
    }

    void check(const wddm::GraphCache& cache, const Ledger& ledger) {
        CHECK(released == ledger.released);
        const auto stats = cache.stats();
        CHECK(stats.live_instantiations == entries.size());
        CHECK(stats.live_instantiations == ledger.created - ledger.destroyed);
        CHECK(stats.live_vram_bytes == bytes() && bytes() == ledger.bytes);
        CHECK(stats.max_graph_vram_bytes == budget && stats.live_vram_bytes <= budget);
        CHECK(stats.pinned_vram_bytes == bytes(true));
        CHECK(stats.hits == hits && stats.misses == misses && stats.evictions == evictions);
        CHECK(stats.hit_rate() == (hits + misses ? static_cast<double>(hits) /
                                                   static_cast<double>(hits + misses) : 0.0));
        std::size_t pins = 0;
        for (std::uint32_t i = 0; i < key_count; ++i) {
            const auto ref = find(i);
            const auto actual = cache.peek(key(i));
            CHECK(actual.has_value() == (ref != entries.end()));
            CHECK(actual.has_value() == (ledger.live[i] != nullptr));
            if (actual) {
                CHECK(actual->handle == ledger.live[i]);
                CHECK(actual->estimated_vram_bytes == ref->bytes);
                CHECK(actual->pinned == ref->pinned);
                pins += ref->pinned;
            }
        }
        CHECK(stats.pinned_count == pins);
    }
};

} // namespace

int main() {
    Ledger ledger;
    Model model;
    std::mt19937 random(0xdec0de);
    {
        wddm::GraphCache cache(capacity, initial_budget, Ledger::destroy, &ledger);
        for (int step = 0; step < 100'000; ++step) {
            ledger.released.clear();
            model.released.clear();
            const auto id = static_cast<std::uint32_t>(random() % key_count);
            const auto op = random() % 100;
            if (op < 49) {
                const Entry entry{id, random() % 101, random() % 12 == 0};
                const bool succeed = random() % 25 != 0;
                const bool hit = model.request(id);
                const bool should_create = !hit && model.admit(entry, succeed);
                bool called = false;
                auto* result = cache.get_or_create(key(id), entry.bytes, [&]() noexcept -> Graph* {
                    CHECK(should_create && !called);
                    called = true;
                    return succeed ? ledger.create(id, entry.bytes, model.budget) : nullptr;
                }, entry.pinned);
                CHECK(called == should_create);
                CHECK(result == ledger.live[id]);
            } else if (op < 72) {
                const bool hit = model.request(id);
                CHECK(cache.lookup(key(id)) == (hit ? ledger.live[id] : nullptr));
            } else if (op < 83) {
                const bool pin = random() % 2 != 0;
                const auto it = model.find(id);
                CHECK(cache.set_pinned(key(id), pin) == (it != model.entries.end()));
                if (it != model.entries.end() && it->pinned != pin) {
                    it->pinned = pin;
                    std::rotate(it, it + 1, model.entries.end());
                }
            } else if (op < 91) {
                const auto it = model.find(id);
                CHECK(cache.erase(key(id)) == (it != model.entries.end()));
                if (it != model.entries.end()) {
                    model.released.push_back(id);
                    model.entries.erase(it);
                }
            } else if (op < 99) {
                const auto budget = random() % 1025;
                const bool allowed = model.bytes(true) <= budget;
                CHECK(cache.set_budget(budget) == allowed);
                if (allowed) {
                    model.budget = budget;
                    while (model.bytes() > budget) {
                        model.evict();
                    }
                }
            } else {
                cache.clear();
                for (auto e : model.entries) {
                    model.released.push_back(e.id);
                }
                model.entries.clear();
                std::sort(model.released.begin(), model.released.end());
                std::sort(ledger.released.begin(), ledger.released.end());
            }
            model.check(cache, ledger);
        }
        ledger.released.clear();
    }
    CHECK(ledger.created > 10'000 && model.evictions > 1'000);
    CHECK(ledger.created == ledger.destroyed && ledger.bytes == 0);
    for (auto* handle : ledger.live) {
        CHECK(!handle);
    }
    std::printf("100000 operations, %zu created, %zu destroyed, %zu live\n",
                ledger.created, ledger.destroyed, ledger.created - ledger.destroyed);
}
