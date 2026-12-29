#include "check.hpp"

#include <algorithm>
#include <random>
#include <vector>

using namespace evict_shield;

namespace test {

// Independent slow model. A timestamp and a linear search replace every ring
// and the hash index. Smaller ranks have eviction priority.
class Reference {
    enum class Kind { Free, Scan, Candidate, Once, Hot };
    struct Entry {
        Kind kind = Kind::Free;
        ExpertId key = 0;
        RequestId request = 0;
        std::uint64_t time = 0;
        std::uint32_t pins = 0;
    };
    static constexpr int exclude = 100;
    std::vector<Entry> entries_;
    Config config_;
    std::uint64_t time_ = 0;

    std::size_t count(Kind kind) const {
        return static_cast<std::size_t>(std::count_if(entries_.begin(), entries_.end(),
            [kind](const Entry& entry) { return entry.kind == kind; }));
    }

    template<class Rank>
    SlotId oldest(Rank rank) const {
        int priority = exclude;
        SlotId best = no_slot;
        for (SlotId i = 0; i < entries_.size(); ++i) {
            const auto& entry = entries_[i];
            if (entry.pins == 0) {
                const int score = rank(entry.kind);
                if (score < priority || (score == priority && best != no_slot &&
                                         entry.time < entries_[best].time)) {
                    priority = score;
                    best = i;
                }
            }
        }
        return best;
    }

    SlotId select(RequestId request, bool prefill, bool tail) const {
        const bool full = this->count(Kind::Scan) == entries_.size() - config_.min_decode_floor;
        const bool reserve = this->count(Kind::Once) + this->count(Kind::Hot) <= config_.min_decode_floor;
        const auto front = this->oldest([](Kind k) { return k == Kind::Candidate ? 0 : exclude; });
        const bool current = front != no_slot && entries_[front].request == request;
        return this->oldest([=](Kind kind) {
            if (!prefill) {
                return static_cast<int>(kind);
            }
            if (full) {
                return kind == Kind::Scan ? 0 : exclude;
            }
            switch (kind) {
            case Kind::Free: return 0;
            case Kind::Scan: return tail ? 1 : 5;
            case Kind::Candidate: return current ? 6 : 2;
            case Kind::Once: return reserve ? exclude : 3;
            case Kind::Hot: return reserve ? exclude : 4;
            }
            return exclude;
        });
    }

public:
    explicit Reference(Config config) : entries_(config.capacity), config_(config) {
        for (auto& entry : entries_) {
            entry.time = ++time_;
        }
    }

    bool pin(SlotId id, bool acquire) {
        auto& entry = entries_[id];
        if (entry.kind == Kind::Free || (!acquire && entry.pins == 0)) {
            return false;
        }
        if (acquire) {
            ++entry.pins;
        } else if (--entry.pins == 0) {
            entry.time = ++time_;
        }
        return true;
    }

    bool erase(ExpertId key) {
        for (auto& entry : entries_) {
            if (entry.kind != Kind::Free && entry.key == key && entry.pins == 0) {
                entry.kind = Kind::Free;
                entry.time = ++time_;
                return true;
            }
        }
        return false;
    }

    Access step(ExpertId key, RequestId request, bool prefill, bool tail) {
        for (SlotId i = 0; i < entries_.size(); ++i) {
            auto& entry = entries_[i];
            if (entry.kind == Kind::Free || entry.key != key) {
                continue;
            }
            Access result{Status::Hit, i};
            if (entry.kind == Kind::Scan) {
                if (entry.request != request || tail) {
                    result.promoted = true;
                    entry.request = request;
                    entry.kind = prefill ? Kind::Candidate : Kind::Once;
                    entry.time = ++time_;
                }
            } else if (!prefill) {
                if (entry.kind == Kind::Candidate) {
                    entry.kind = Kind::Once;
                } else if (entry.kind == Kind::Once) {
                    const auto limit = (std::max)(std::size_t{1}, entries_.size() * 3 / 4);
                    if (this->count(Kind::Hot) == limit) {
                        const auto drop = this->oldest([](Kind k) { return k == Kind::Hot ? 0 : exclude; });
                        if (drop != no_slot) {
                            entries_[drop].kind = Kind::Once;
                            entries_[drop].time = ++time_;
                        }
                    }
                    if (this->count(Kind::Hot) < limit) {
                        entry.kind = Kind::Hot;
                    }
                }
                entry.time = ++time_;
            }
            return result;
        }
        const auto id = this->select(request, prefill, tail);
        if (id == no_slot) {
            return {Status::Blocked};
        }
        auto& entry = entries_[id];
        Access result{Status::Inserted, id};
        if (entry.kind != Kind::Free) {
            result.evicted = entry.key;
        }
        entry = {prefill ? (tail ? Kind::Candidate : Kind::Scan) : Kind::Once,
                 key, request, ++time_, 0};
        result.promoted = tail;
        return result;
    }

    void verify(const SlotManager& manager) const {
        CHECK(manager.CheckInvariants());
        CHECK(manager.scratch_count() == this->count(Kind::Scan));
        CHECK(manager.protected_count() == entries_.size() - this->count(Kind::Free) - this->count(Kind::Scan));
        for (SlotId i = 0; i < entries_.size(); ++i) {
            const auto& expected = entries_[i];
            const auto actual = manager.Inspect(i);
            CHECK(actual.has_value() == (expected.kind != Kind::Free));
            if (actual) {
                CHECK(manager.Lookup(expected.key) == i);
                CHECK(actual->expert == expected.key && actual->pins == expected.pins);
                CHECK((actual->queue == Queue::PrefillScratch) == (expected.kind == Kind::Scan));
            }
        }
    }
};

void compare(Config config) {
    SlotManager manager(config);
    Reference ref(config);
    std::mt19937 gen(77291);
    for (std::size_t cycle = 0; cycle < 300; ++cycle) {
        const RequestId request = cycle / 2;
        CHECK(manager.EnterPrefill(request, 16));
        for (std::size_t i = 0; i < 32; ++i) {
            if (i == 16) {
                CHECK(manager.ExitPrefill());
            }
            const auto key = gen() % (2 * config.capacity + 1);
            const auto id = static_cast<SlotId>(gen() % config.capacity);
            const auto action = gen() % 16;
            if (action <= 2) {
                CHECK(manager.Pin(id) == ref.pin(id, true));
            } else if (action <= 6) {
                CHECK(manager.Unpin(id) == ref.pin(id, false));
            } else if (action == 7) {
                CHECK(manager.Erase(key) == ref.erase(key));
            } else {
                const auto actual = i < 16 ? manager.PrefillStep(key, i) : manager.DecodeStep(key);
                const auto expected = ref.step(key, request, i < 16, i < 16 && 16 - i <= config.tail_tokens);
                CHECK(actual.status == expected.status);
                CHECK(actual.slot == expected.slot);
                CHECK(actual.evicted == expected.evicted);
                CHECK(actual.promoted == expected.promoted);
            }
            ref.verify(manager);
        }
    }
}

}  // namespace test

int main() {
    test::compare({1, 0, 2});
    test::compare({5, 5, 16});
    test::compare({8, 0, 0});
    test::compare({13, 9, 3});
    test::compare({32, 20, 8});
}
