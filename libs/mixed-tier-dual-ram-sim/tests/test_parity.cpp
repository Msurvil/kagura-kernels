#include "test.hpp"
#include <dualram/workload.hpp>

#include <optional>
#include <vector>

using namespace dualram;
using Id = std::uint32_t;

// Slow reference: one ordered vector, oldest first, protected suffix.
struct Reference {
    Id capacity;
    Policy policy;
    std::vector<Id> order{};
    std::size_t protected_count{};

    bool contains(Id id) const {
        return std::find(order.begin(), order.end(), id) != order.end();
    }

    bool touch(Id id) {
        const auto it = std::find(order.begin(), order.end(), id);
        if (it == order.end()) return false;
        const auto distance = static_cast<std::size_t>(order.end() - it);
        if (policy == Policy::SLRU && distance > protected_count && protected_count < capacity / 2)
            ++protected_count;
        order.erase(it);
        order.push_back(id);
        return true;
    }

    std::optional<Id> admit(Id id) {
        if (!capacity) return id;
        std::optional<Id> victim;
        if (order.size() == capacity) {
            victim = order.front();
            order.erase(order.begin());
        }
        order.insert(order.begin() + static_cast<std::ptrdiff_t>(order.size() - protected_count), id);
        return victim;
    }
};

struct Oracle {
    LayerConfig config;
    Reference dyn{config.dynamic_slots, config.dynamic_policy};
    Reference mid{config.host.mid, config.mid_policy};
    Reference low{config.host.low, config.low_policy};

    Tier lookup(Id id) {
        if (id < config.core_slots) return Tier::FastCoreMid;
        if (dyn.touch(id)) return Tier::FastDynLow;
        dyn.admit(id);
        if (mid.touch(id)) return Tier::HostMid;
        if (low.touch(id)) return Tier::HostLow;
        if (auto victim = mid.admit(id)) low.admit(*victim);
        return Tier::ColdMiss;
    }
};

int main() {
    const Model model{{3, 19, 3}, 11, 5};
    SplitMix64 rng(2026);
    std::array<Request, 37> batch{};
    std::array<Tier, 37> tiers{};
    for (unsigned mask = 0; mask < 8; ++mask) {
        const auto policy = [mask](unsigned bit) {
            return mask & (1u << bit) ? Policy::SLRU : Policy::LRU;
        };
        const std::array layouts{
            LayerConfig{2, 3, {6, 5}, policy(0), policy(1), policy(2)},
            LayerConfig{0, 1, {0, 7}, policy(0), policy(1), policy(2)},
            LayerConfig{1, 0, {5, 1}, policy(0), policy(1), policy(2)}
        };
        Router router(model, layouts);
        std::array refs{Oracle{layouts[0]}, Oracle{layouts[1]}, Oracle{layouts[2]}};
        Counters expected;
        for (int round = 0; round < 300; ++round) {
            for (auto& r : batch)
                r = {static_cast<Id>(rng.next() % 3), static_cast<Id>(rng.next() % 19)};
            CHECK(router.route_batch(batch, tiers) == RouteStatus::Ok);
            for (std::size_t i = 0; i < batch.size(); ++i) {
                const auto [layer, id] = batch[i];
                const auto tier = refs[layer].lookup(id);
                CHECK(tier == tiers[i]);
                ++expected.counts[index(tier)];
                if (tier == Tier::ColdMiss && layouts[layer].host.mid) ++expected.cold_mid_reads;
            }
            CHECK(router.audit());
            CHECK(router.counters() == expected);
            CHECK(router.counters().hits() + router.counters().misses()
                  == static_cast<std::size_t>(round + 1) * batch.size());
            CHECK(router.cold_bytes() == expected.misses() * 5 + expected.cold_mid_reads * 6);
            for (Id l = 0; l < 3; ++l) {
                for (Id id = 0; id < 19; ++id) {
                    CHECK(router.contains({l, id}, Tier::FastDynLow) == refs[l].dyn.contains(id));
                    CHECK(router.contains({l, id}, Tier::HostMid) == refs[l].mid.contains(id));
                    CHECK(router.contains({l, id}, Tier::HostLow) == refs[l].low.contains(id));
                }
            }
        }
    }
}
