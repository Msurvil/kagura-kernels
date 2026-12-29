// SPDX-License-Identifier: MIT
#include <seqlock_rcu/qsbr.hpp>

#include "check.hpp"

#include <memory>
#include <stdexcept>
#include <type_traits>

using seqlock_rcu::QsbrDomain;
using seqlock_rcu::RcuBox;

struct Tracked {
    static inline int live = 0;
    int id;

    explicit Tracked(int value) : id(value) { ++live; }
    Tracked(const Tracked&) = delete;
    ~Tracked() { --live; }
};

static_assert(!std::is_copy_constructible_v<QsbrDomain::Reader>);
static_assert(!std::is_copy_constructible_v<RcuBox<Tracked>>);

int main() {
    {
        QsbrDomain domain(2);
        RcuBox<Tracked> configs(domain, std::make_unique<Tracked>(1));
        RcuBox<int> routes(domain);
        auto first = domain.register_thread();
        CHECK(routes.read(first) == nullptr);
        routes.update(std::make_unique<int>(17));

        const auto* one = configs.read(first);
        configs.update(std::make_unique<Tracked>(2));
        auto second = domain.register_thread();
        const auto* two = configs.read(second);
        configs.update(std::make_unique<Tracked>(3));
        CHECK(domain.pending() == 2 && domain.collect() == 0);
        CHECK(Tracked::live == 3 && one->id == 1);

        bool full = false;
        try {
            [[maybe_unused]] auto excess = domain.register_thread();
        } catch (const std::length_error&) {
            full = true;
        }
        CHECK(full);

        // The second registration is too late to have borrowed object 1.
        first.quiescent_state();
        CHECK(domain.collect() == 1 && domain.pending() == 1);
        CHECK(Tracked::live == 2 && two->id == 2);
        domain.unregister_thread(second);
        CHECK(domain.collect() == 1 && Tracked::live == 1);

        {
            auto reused = domain.register_thread();
            const auto* three = configs.read(reused);
            const int* route = routes.read(reused);
            configs.update(nullptr);
            routes.update(std::make_unique<int>(29));
            first.quiescent_state();
            CHECK(domain.pending() == 2 && domain.collect() == 0);
            CHECK(three->id == 3 && *route == 17);
        }
        CHECK(domain.collect() == 2 && Tracked::live == 0);
        CHECK(configs.read(first) == nullptr && *routes.read(first) == 29);

        // A stopped reader cannot delay publication. Once it ticks, automatic
        // cleanup and a final explicit pass must account for the whole queue.
        for (int i = 0; i < 100; ++i) {
            configs.update(std::make_unique<Tracked>(i));
        }
        CHECK(configs.read(first)->id == 99 && Tracked::live == 100);
        first.quiescent_state();
        configs.update(std::make_unique<Tracked>(100));
        CHECK(Tracked::live < 101 && Tracked::live >= 2);
        first.quiescent_state();
        domain.collect();
        CHECK(Tracked::live == 1 && domain.pending() == 0);
        configs.update(nullptr);
        CHECK(domain.pending() == 1);
    }
    CHECK(Tracked::live == 0);

    QsbrDomain empty(0);
    RcuBox<Tracked> solo(empty, std::make_unique<Tracked>(42));
    solo.update(nullptr);
    CHECK(empty.pending() == 0 && Tracked::live == 0);
}
