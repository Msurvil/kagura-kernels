#include "support.hpp"

#include <algorithm>
#include <array>
#include <random>
#include <tuple>
#include <vector>

namespace {

// A deliberately simple oracle. Scan every expert to find victims, use
// absolute probe numbers for aging, and sort candidates by comparison.
struct Record {
    int slot = -1;
    unsigned score = 0;
    std::uint64_t stamp = 0;
    bool pinned = false;
};

struct Model {
    hot_lfu::Config cfg;
    std::vector<Record> entries;
    int used = 0;
    std::uint64_t time = 0;
    std::uint64_t probes = 0;
    hot_lfu::Telemetry stats;

    explicit Model(hot_lfu::Config c) : cfg(c), entries(c.experts) {}

    void seed(int id, bool pinned) {
        entries[id] = {used++, 1, ++time, pinned};
    }

    int victim() const {
        int id = -1;
        for (int e = 0; e < cfg.experts; ++e) {
            const auto& r = entries[e];
            if (r.slot < 0 || r.pinned) continue;
            if (id < 0 || std::tie(r.score, r.stamp) < std::tie(entries[id].score, entries[id].stamp))
                id = e;
        }
        return id;
    }

    int target() const {
        if (used < cfg.slots) return used;
        const int e = victim();
        return e < 0 ? -1 : entries[e].slot;
    }

    bool qualifies(int id) const {
        const auto& r = entries[id];
        if (r.slot >= 0 || !r.score) return false;
        if (used < cfg.slots) return true;
        const int v = victim();
        return v >= 0 && r.score > entries[v].score;
    }

    int probe(int id) {
        if (cfg.aging_interval && probes && probes % cfg.aging_interval == 0) {
            for (auto& r : entries) {
                r.score /= 2;
                if (r.slot >= 0 && !r.score) r.score = 1;
            }
        }
        ++probes;
        auto& r = entries[id];
        r.stamp = ++time;
        if (r.score < 255) ++r.score;
        if (r.slot >= 0) {
            ++stats.gpu_hits;
            return r.slot;
        }

        ++stats.cpu_misses;
        int n = 0;
        int oldest = id;
        for (int e = 0; e < cfg.experts; ++e) {
            const auto& g = entries[e];
            if (g.slot < 0 && g.score) {
                ++n;
                if (g.stamp < entries[oldest].stamp) oldest = e;
            }
        }
        if (n > cfg.ghost_capacity) entries[oldest] = {};
        if (!qualifies(id)) ++stats.ghost_rejections;
        return -1;
    }

    hot_lfu::Placement promote(int e) {
        if (!qualifies(e)) return {};
        const int dest = target();
        const int old = used == cfg.slots ? victim() : -1;
        entries[e].slot = dest;
        entries[e].stamp = ++time;
        if (old >= 0) {
            entries[old].slot = -1;
            entries[old].stamp = time;
            ++stats.evictions;
        } else {
            ++used;
        }
        ++stats.promotions;
        return {dest, old};
    }

    void compare(const hot_lfu::Cache& cache) const {
        CHECK(cache.check_invariants());
        CHECK(cache.victim_slot() == target() && cache.resident_count() == used);
        int ghosts = 0;
        for (int e = 0; e < cfg.experts; ++e) {
            const auto& r = entries[e];
            CHECK(cache.slot_of(e) == r.slot);
            CHECK(cache.ghost_frequency(e) == (r.slot < 0 ? r.score : 0));
            if (r.slot < 0) {
                if (r.score) ++ghosts;
            } else {
                const auto s = cache.slot(r.slot);
                CHECK(s.expert == e && s.frequency == r.score);
                CHECK(s.pinned == r.pinned && s.last_use == r.stamp);
            }
        }
        CHECK(ghosts == cache.ghost_count());
        const auto t = cache.telemetry();
        CHECK(t.cpu_misses == stats.cpu_misses && t.gpu_hits == stats.gpu_hits);
        CHECK(t.evictions == stats.evictions && t.promotions == stats.promotions);
        CHECK(t.ghost_rejections == stats.ghost_rejections);
        const double rate = probes ? static_cast<double>(stats.gpu_hits) / static_cast<double>(probes)
                                   : 0.0;
        CHECK(t.hit_rate() == rate);
    }
};

void replay(hot_lfu::Config config, int pins, std::mt19937& random) {
    hot_lfu::Cache cache(config);
    Model reference(config);
    for (int i = 0; i < pins; ++i) {
        CHECK(cache.seed(i, true) == i);
        reference.seed(i, true);
    }

    std::array<int, 16> ids{};
    std::array<int, 16> actual{};
    std::array<int, 16> expected{};
    std::array<hot_lfu::Candidate, 16> candidates{};
    std::vector<int> ranked;
    for (int step = 0; step < 4000; ++step) {
        const std::size_t n = random() % 17;
        const std::size_t limit = random() % 17;
        ranked.clear();
        for (std::size_t i = 0; i < n; ++i) {
            const int e = static_cast<int>(random() % config.experts);
            ids[i] = e;
            expected[i] = reference.probe(e);
            if (std::find(ranked.begin(), ranked.end(), e) == ranked.end()) ranked.push_back(e);
        }
        std::erase_if(ranked, [&](int id) { return !reference.qualifies(id); });
        std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            const auto& x = reference.entries[a];
            const auto& y = reference.entries[b];
            return std::tie(x.score, x.stamp) > std::tie(y.score, y.stamp);
        });
        const auto written = cache.probe_batch(std::span{ids}.first(n), actual,
                                               std::span{candidates}.first(limit));
        CHECK(written == std::min(limit, ranked.size()));
        for (std::size_t i = 0; i < n; ++i) CHECK(actual[i] == expected[i]);
        reference.compare(cache);

        for (std::size_t i = 0; i < written; ++i) {
            const auto& r = reference.entries[ranked[i]];
            CHECK(candidates[i].expert == ranked[i] && candidates[i].frequency == r.score);
            CHECK(candidates[i].last_use == r.stamp);
        }
        for (std::size_t i = 0; i <= written; ++i) {
            const int id = i == written ? static_cast<int>(random() % config.experts) : ranked[i];
            const auto a = cache.promote(id);
            const auto b = reference.promote(id);
            CHECK(a.slot == b.slot && a.evicted == b.evicted);
            reference.compare(cache);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 random(2047);
    ::replay({11, 4, 3, 19}, 1, random);
    ::replay({17, 7, 17, 127}, 2, random);
    ::replay({5, 1, 1, 3}, 0, random);
    ::replay({6, 3, 5, 0}, 0, random);
    ::replay({9, 2, 7, 8}, 2, random);
}
