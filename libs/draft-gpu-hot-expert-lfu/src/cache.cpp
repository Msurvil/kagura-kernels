#include "hot_lfu/cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <vector>

namespace hot_lfu {
namespace {

constexpr unsigned max_score = 255;
constexpr unsigned levels = max_score + 1;

// Four machine words bound both minimum-victim and maximum-candidate searches.
struct Scores {
    std::array<std::uint64_t, levels / 64> words{};

    void add(unsigned f) noexcept { words[f / 64] |= std::uint64_t{1} << (f % 64); }
    void remove(unsigned f) noexcept { words[f / 64] &= ~(std::uint64_t{1} << (f % 64)); }
    bool contains(unsigned f) const noexcept { return (words[f / 64] >> (f % 64)) & 1; }

    // Score zero is reserved for absence.
    unsigned lowest() const noexcept {
        for (unsigned w = 0; w < words.size(); ++w) {
            if (words[w]) return w * 64 + std::countr_zero(words[w]);
        }
        return 0;
    }

    unsigned highest() const noexcept {
        for (unsigned w = static_cast<unsigned>(words.size()); w-- > 0;) {
            if (words[w]) return w * 64 + 63 - std::countl_zero(words[w]);
        }
        return 0;
    }
};

struct Links {
    int prev = miss;
    int next = miss;
};

// Links live in the records. Each list stores only its endpoints.
struct Chain {
    int first = miss;
    int last = miss;

    template<class T>
    void append(std::vector<T>& nodes, int i, Links T::*field) noexcept {
        nodes[i].*field = {last, miss};
        if (last == miss) first = i;
        else (nodes[last].*field).next = i;
        last = i;
    }

    template<class T>
    void erase(std::vector<T>& nodes, int i, Links T::*field) noexcept {
        const auto [prev, next] = nodes[i].*field;
        if (prev == miss) first = next;
        else (nodes[prev].*field).next = next;
        if (next == miss) last = prev;
        else (nodes[next].*field).prev = prev;
        nodes[i].*field = {};
    }
};

struct Resident {
    Slot info;
    Links bucket;
    Links recency;
};

struct Ghost {
    int expert = miss;
    unsigned frequency = 0;
    std::uint64_t last_use = 0;
    Links recency;
    int rank_next = miss;
};

void check_index(int index, int count) {
    if (index < 0 || index >= count) throw std::out_of_range("hot_lfu index out of range");
}

}  // namespace

struct Cache::State {
    Config config;
    std::vector<int> slot_of;
    std::vector<int> ghost_of;
    std::vector<Resident> slots;
    std::vector<Ghost> ghosts;

    int residents = 0;
    int tracked = 0;
    int free_head = 0;
    Chain recency;
    Chain ghost_lru;
    Scores occupied;
    std::array<Chain, levels> buckets{};
    std::array<Chain, levels> ranks{};  // Scratch, initialized lazily per used score.
    std::uint64_t clock = 0;
    std::uint64_t until_age;
    Telemetry stats;

    explicit State(Config c)
        : config(c), slot_of(c.experts, miss), ghost_of(c.experts, miss),
          slots(c.slots), ghosts(c.ghost_capacity), until_age(c.aging_interval) {
        for (int i = 0; i + 1 < c.ghost_capacity; ++i) ghosts[i].recency.next = i + 1;
    }

    int victim() const noexcept {
        if (residents < config.slots) return residents;
        return buckets[occupied.lowest()].first;
    }

    unsigned threshold() const noexcept {
        const int i = victim();
        return i == miss ? max_score : slots[i].info.frequency;
    }

    void unlink_bucket(int i) noexcept {
        const auto f = slots[i].info.frequency;
        buckets[f].erase(slots, i, &Resident::bucket);
        if (buckets[f].first == miss) occupied.remove(f);
    }

    void link_bucket(int i) noexcept {
        const auto f = slots[i].info.frequency;
        buckets[f].append(slots, i, &Resident::bucket);
        occupied.add(f);
    }

    void install(int i, int expert, unsigned f, bool pinned) noexcept {
        slot_of[expert] = i;
        slots[i].info = {expert, f, ++clock, pinned};
        recency.append(slots, i, &Resident::recency);
        if (!pinned) link_bucket(i);
    }

    void hit(int i) noexcept {
        auto& s = slots[i].info;
        if (!s.pinned) unlink_bucket(i);
        s.frequency = std::min(max_score, s.frequency + 1);
        s.last_use = clock;
        recency.erase(slots, i, &Resident::recency);
        recency.append(slots, i, &Resident::recency);
        if (!s.pinned) link_bucket(i);
        ++stats.gpu_hits;
    }

    void forget(int i) noexcept {
        ghost_lru.erase(ghosts, i, &Ghost::recency);
        ghost_of[ghosts[i].expert] = miss;
        ghosts[i] = {};
        ghosts[i].recency.next = free_head;
        free_head = i;
        --tracked;
    }

    void remember(int expert, unsigned f) noexcept {
        if (free_head == miss) forget(ghost_lru.first);
        const int i = free_head;
        free_head = ghosts[i].recency.next;
        ++tracked;
        ghost_of[expert] = i;
        auto& g = ghosts[i];
        g.expert = expert;
        g.frequency = f;
        g.last_use = clock;
        ghost_lru.append(ghosts, i, &Ghost::recency);
    }

    void shadow_miss(int expert) noexcept {
        int i = ghost_of[expert];
        if (i == miss) {
            remember(expert, 1);
            i = ghost_of[expert];
        } else {
            auto& g = ghosts[i];
            g.frequency = std::min(max_score, g.frequency + 1);
            g.last_use = clock;
            ghost_lru.erase(ghosts, i, &Ghost::recency);
            ghost_lru.append(ghosts, i, &Ghost::recency);
        }
        ++stats.cpu_misses;
        if (ghosts[i].frequency <= threshold()) ++stats.ghost_rejections;
    }

    void age() noexcept {
        // Replaying the global order merges tied buckets in timestamp order.
        for (int i = recency.first; i != miss; i = slots[i].recency.next) {
            auto& s = slots[i].info;
            if (!s.pinned) unlink_bucket(i);
            s.frequency = std::max(1u, s.frequency / 2);
            if (!s.pinned) link_bucket(i);
        }
        for (int i = ghost_lru.first; i != miss;) {
            const int next = ghosts[i].recency.next;
            ghosts[i].frequency /= 2;
            if (ghosts[i].frequency == 0) forget(i);
            i = next;
        }
    }

    std::size_t rank(std::size_t batch_size, std::span<Candidate> out) noexcept {
        const unsigned floor = threshold();
        if (out.empty() || floor == max_score) return 0;

        // The surviving misses of this batch form a contiguous MRU suffix.
        // Walk newest first, so equal scores already have the desired order.
        Scores pending;
        for (int i = ghost_lru.last; i != miss; i = ghosts[i].recency.prev) {
            auto& g = ghosts[i];
            if (clock - g.last_use >= batch_size) break;
            const auto f = g.frequency;
            if (f <= floor) continue;
            auto& chain = ranks[f];
            if (!pending.contains(f)) {
                pending.add(f);
                chain.first = i;
            } else {
                ghosts[chain.last].rank_next = i;
            }
            chain.last = i;
            g.rank_next = miss;
        }

        std::size_t count = 0;
        while (const auto f = pending.highest()) {
            pending.remove(f);
            for (int i = ranks[f].first; i != miss; i = ghosts[i].rank_next) {
                const auto& g = ghosts[i];
                out[count++] = {g.expert, f, g.last_use};
                if (count == out.size()) return count;
            }
        }
        return count;
    }
};

Cache::Cache(Config c) {
    if (c.experts <= 0 || c.slots <= 0 || c.slots > c.experts ||
        c.ghost_capacity <= 0 || c.ghost_capacity > c.experts) {
        throw std::invalid_argument("slots and ghost_capacity must be in [1, experts]");
    }
    state_ = std::make_unique<State>(c);
}

Cache::~Cache() = default;
Cache::Cache(Cache&&) noexcept = default;
Cache& Cache::operator=(Cache&&) noexcept = default;

int Cache::seed(int expert, bool pinned) {
    auto& s = *state_;
    check_index(expert, s.config.experts);
    if (s.slot_of[expert] != miss || s.residents == s.config.slots) return miss;
    if (s.ghost_of[expert] != miss) s.forget(s.ghost_of[expert]);
    const int index = s.residents++;
    s.install(index, expert, 1, pinned);
    return index;
}

std::size_t Cache::probe_batch(std::span<const int> ids, std::span<int> out_slots,
                               std::span<Candidate> candidates) {
    auto& s = *state_;
    if (out_slots.size() < ids.size()) throw std::invalid_argument("short slot output");
    for (int expert : ids) check_index(expert, s.config.experts);

    bool any_miss = false;
    for (std::size_t n = 0; n < ids.size(); ++n) {
        if (s.config.aging_interval) {
            if (!s.until_age) {
                s.age();
                s.until_age = s.config.aging_interval;
            }
            --s.until_age;
        }
        ++s.clock;
        const int expert = ids[n];
        const int i = s.slot_of[expert];
        out_slots[n] = i;
        if (i == miss) {
            any_miss = true;
            s.shadow_miss(expert);
        } else {
            s.hit(i);
        }
    }
    return any_miss ? s.rank(ids.size(), candidates) : 0;
}

Placement Cache::promote(int expert) {
    auto& s = *state_;
    check_index(expert, s.config.experts);
    const int g = s.ghost_of[expert];
    if (g == miss) return {};
    const unsigned f = s.ghosts[g].frequency;
    const int i = s.victim();
    if (i == miss || f <= s.slots[i].info.frequency) return {};

    const auto old = s.slots[i].info;
    s.forget(g);
    if (old.expert == miss) {
        ++s.residents;
    } else {
        s.unlink_bucket(i);
        s.recency.erase(s.slots, i, &Resident::recency);
        s.slot_of[old.expert] = miss;
        ++s.stats.evictions;
    }
    s.install(i, expert, f, false);
    if (old.expert != miss) s.remember(old.expert, old.frequency);
    ++s.stats.promotions;
    return {i, old.expert};
}

int Cache::slot_of(int expert) const {
    check_index(expert, state_->config.experts);
    return state_->slot_of[expert];
}

Slot Cache::slot(int index) const {
    check_index(index, state_->config.slots);
    return state_->slots[index].info;
}

unsigned Cache::ghost_frequency(int expert) const {
    check_index(expert, state_->config.experts);
    const int i = state_->ghost_of[expert];
    return i == miss ? 0 : state_->ghosts[i].frequency;
}

int Cache::resident_count() const noexcept { return state_->residents; }
int Cache::ghost_count() const noexcept { return state_->tracked; }
int Cache::victim_slot() const noexcept { return state_->victim(); }
Telemetry Cache::telemetry() const noexcept { return state_->stats; }

namespace {

// Check both link directions, reject cycles, and verify the strict ordering
// used for victim ties. The caller checks membership and the total length.
template<class T, class Timestamp>
int audit_chain(const Chain& chain, const std::vector<T>& nodes, Links T::*field,
                Timestamp timestamp) noexcept {
    int count = 0;
    int prev = miss;
    std::uint64_t last_stamp = 0;
    for (int i = chain.first; i != miss;) {
        if (i < 0 || i >= static_cast<int>(nodes.size())) return -1;
        const auto& links = nodes[i].*field;
        const auto stamp = timestamp(nodes[i]);
        if (links.prev != prev || stamp <= last_stamp) return -1;
        last_stamp = stamp;
        prev = i;
        i = links.next;
        ++count;
    }
    return chain.last == prev ? count : -1;
}

}  // namespace

bool Cache::check_invariants() const noexcept {
    const auto& s = *state_;
    const auto [experts, capacity, history, interval] = s.config;
    if (s.residents < 0 || s.residents > capacity || s.tracked < 0 || s.tracked > history ||
        s.until_age > interval || s.stats.evictions > s.stats.promotions ||
        s.stats.ghost_rejections > s.stats.cpu_misses) return false;

    int mapped = 0;
    int shadowed = 0;
    for (int e = 0; e < experts; ++e) {
        const int i = s.slot_of[e];
        const int g = s.ghost_of[e];
        if (i != miss) {
            if (g != miss || i < 0 || i >= s.residents || s.slots[i].info.expert != e)
                return false;
            ++mapped;
        }
        if (g != miss) {
            if (g < 0 || g >= history || s.ghosts[g].expert != e) return false;
            ++shadowed;
        }
    }
    if (mapped != s.residents || shadowed != s.tracked) return false;

    int dynamic = 0;
    for (int i = 0; i < capacity; ++i) {
        const auto& info = s.slots[i].info;
        if (i >= s.residents) {
            if (info.expert != miss || info.frequency || info.last_use || info.pinned) return false;
        } else {
            if (!info.frequency || info.frequency > max_score || info.last_use > s.clock)
                return false;
            if (!info.pinned) ++dynamic;
        }
    }

    if (audit_chain(s.recency, s.slots, &Resident::recency, [](const Resident& r) {
            return r.info.last_use;
        }) != s.residents) return false;

    int bucketed = 0;
    for (unsigned f = 0; f < levels; ++f) {
        const auto& chain = s.buckets[f];
        if (s.occupied.contains(f) != (chain.first != miss)) return false;
        const int count = audit_chain(chain, s.slots, &Resident::bucket, [f](const Resident& r) {
            return r.info.pinned || r.info.frequency != f ? 0 : r.info.last_use;
        });
        if (count < 0) return false;
        bucketed += count;
    }
    if (bucketed != dynamic) return false;

    if (audit_chain(s.ghost_lru, s.ghosts, &Ghost::recency, [&s](const Ghost& g) {
            return g.frequency && g.frequency <= max_score && g.last_use <= s.clock &&
                   g.expert >= 0 && g.expert < s.config.experts &&
                   s.ghost_of[g.expert] != miss ? g.last_use : 0;
        }) != s.tracked) return false;

    int free_count = 0;
    for (int i = s.free_head; i != miss; i = s.ghosts[i].recency.next) {
        if (i < 0 || i >= history || s.ghosts[i].expert != miss || ++free_count > history)
            return false;
    }
    return free_count == history - s.tracked;
}

}  // namespace hot_lfu
