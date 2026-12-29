#include "support.hpp"
#include "../src/detail.hpp"

#include <algorithm>
#include <bit>
#include <random>
#include <vector>

using namespace ngram;

namespace {
// A sorted vector makes every promotion and every halving explicit.
struct ReferenceLfu {
    struct Entry {
        RowId id;
        unsigned count;
    };
    std::size_t limit;
    std::vector<Entry> items{};

    void place(Entry e) {
        auto p = std::find_if(items.begin(), items.end(),
                              [&](Entry old) { return old.count <= e.count; });
        items.insert(p, e);
    }

    bool lookup(RowId id, bool halve) {
        if (halve) {
            for (auto& item : items) item.count /= 2;
        }
        auto p = std::find_if(items.begin(), items.end(),
                              [&](Entry e) { return e.id == id; });
        if (p == items.end()) return false;
        Entry updated{id, std::min(p->count + 1, 63u)};
        items.erase(p);
        place(updated);
        return true;
    }

    void add(RowId id) {
        if (items.size() == limit) items.pop_back();
        place({id, 1});
    }
};

// The reference uses unpacked counters, eager full-table aging, and linear
// searches. Only the sketch column mapping is shared with the cache.
struct ReferenceTiny {
    using Queue = std::vector<RowId>;
    unsigned limit;
    unsigned width = std::max(64u, std::bit_ceil(limit));
    unsigned window_limit = std::max(1u, limit / 100);
    unsigned protected_limit = (limit - window_limit) * 4 / 5;
    Queue window{}, probation{}, frequent{};
    std::vector<unsigned> counts = std::vector<unsigned>(4 * width);

    unsigned& cell(RowId id, unsigned row) {
        return counts[row * width + detail::sketch_column(id, row, width)];
    }

    unsigned score(RowId id) {
        unsigned result = 15;
        for (unsigned r = 0; r < 4; ++r) result = std::min(result, cell(id, r));
        return result;
    }

    static bool take(Queue& q, RowId id) {
        auto p = std::find(q.begin(), q.end(), id);
        if (p == q.end()) return false;
        q.erase(p);
        return true;
    }

    bool lookup(RowId id, bool halve) {
        if (halve) {
            for (auto& count : counts) count /= 2;
        }
        for (unsigned r = 0; r < 4; ++r) {
            auto& count = cell(id, r);
            if (count < 15) ++count;
        }
        if (take(window, id)) {
            window.push_back(id);
        } else if (take(frequent, id) || take(probation, id)) {
            frequent.push_back(id);
            if (frequent.size() > protected_limit) {
                probation.push_back(frequent.front());
                frequent.erase(frequent.begin());
            }
        } else {
            return false;
        }
        return true;
    }

    void add(RowId id) {
        window.push_back(id);
        if (window.size() <= window_limit) return;
        const auto candidate = window.front();
        window.erase(window.begin());
        if (window.size() + frequent.size() + probation.size() == limit) {
            if (probation.empty() || score(candidate) <= score(probation.front())) return;
            probation.erase(probation.begin());
        }
        probation.push_back(candidate);
    }
};

template<class Model>
void replay(Model model, Policy policy, unsigned interval) {
    HotRowCache cache(test::exact(model.limit, 16, policy, 1, interval));
    std::mt19937_64 random(20261229);
    std::array<RowId, 23> ids{};
    std::array<RowView, ids.size()> views;
    std::array<std::size_t, ids.size()> misses{};
    unsigned samples = 0;
    for (unsigned batch = 0; batch < 1300; ++batch) {
        for (auto& id : ids) {
            const auto range = (random() & 1) ? 7 : model.limit * 3 + 2;
            id = random() % range;
        }
        if (batch % 11 == 0) ids.fill(batch % 3);
        const auto n = cache.lookup_batch(ids, views, misses);
        std::size_t expected = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool halve = samples && samples % interval == 0;
            ++samples;
            const bool hit = model.lookup(ids[i], halve);
            CHECK(hit == static_cast<bool>(views[i]));
            if (hit) {
                CHECK(test::matches(views[i], test::row<16>(ids[i])));
                views[i].reset();
            } else if (std::find(ids.begin(), ids.begin() + i, ids[i]) == ids.begin() + i) {
                CHECK(expected < n && misses[expected++] == i);
            }
        }
        CHECK(n == expected);
        for (std::size_t j = 0; j < n; ++j) {
            model.add(ids[misses[j]]);
            test::put(cache, ids[misses[j]]);
        }
    }
}
} // namespace

int main() {
    for (unsigned capacity : {1u, 2u, 17u, 203u}) {
        for (unsigned interval : {7u, 137u, 100000u}) {
            replay(ReferenceLfu{capacity}, Policy::lfu, interval);
            replay(ReferenceTiny{capacity}, Policy::w_tinylfu, interval);
        }
    }
}
