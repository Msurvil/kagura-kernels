// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <hazard_ptr_reclaimer/read_mostly_cell.hpp>

#include <atomic>
#include <latch>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {

std::atomic<int> live_objects{0};

struct Tracked {
    const int value;
    std::atomic<int>* const deaths;

    explicit Tracked(int id, std::atomic<int>* counter = nullptr)
        : value(id), deaths(counter) { ++live_objects; }
    Tracked(const Tracked&) = delete;
    ~Tracked() {
        if (deaths) ++*deaths;
        --live_objects;
    }
};

template<class Domain>
void cross_thread_protection() {
    std::atomic<int> deaths{0};
    std::atomic<Tracked*> source{new Tracked(123, &deaths)};
    std::latch protected_now(1), scanned(1);
    Domain domain(2);
    {
        auto writer = domain.register_thread();
        std::thread reader([&] {
            auto thread = domain.register_thread();
            typename Domain::Guard guard(thread);
            auto* p = guard.protect(source);
            CHECK(p && p->value == 123);
            protected_now.count_down();
            scanned.wait();
            CHECK(deaths == 0);
            CHECK(p->value == 123);
        });
        protected_now.wait();
        CHECK(writer.try_retire(source.exchange(nullptr)));
        for (int i = 0; i < 20; ++i) writer.scan();
        CHECK(!domain.reclaim_all());
        CHECK(deaths == 0 && live_objects == 1);
        scanned.count_down();
        reader.join();
        writer.scan();
        CHECK(deaths == 1 && live_objects == 0);
        writer.scan();
        CHECK(deaths == 1);
    }
    CHECK(domain.reclaim_all());
    CHECK(deaths == 1 && live_objects == 0);
}

template<class Domain>
void registry_and_shutdown() {
    expect_throw<std::invalid_argument>([] { Domain invalid(0); });
    expect_throw<std::invalid_argument>([] { Domain invalid(Domain::max_threads + 1); });
    std::atomic<int> deaths{0};
    Domain domain(2);
    {
        auto reader = domain.register_thread();
        std::atomic<Tracked*> source{new Tracked(7, &deaths)};
        {
            typename Domain::Guard guard(reader);
            CHECK(guard.protect(source)->value == 7);
            expect_throw<std::logic_error>([&] { typename Domain::Guard nested(reader); });
            {
                auto writer = domain.register_thread();
                expect_throw<std::length_error>([&] { (void)domain.register_thread(); });
                CHECK(writer.try_retire(source.exchange(nullptr)));
                writer.scan();
            }
            auto reused = domain.register_thread();
            reused.scan();
            CHECK(deaths == 0 && live_objects == 1);
        }
        auto reused = domain.register_thread();
        reused.scan();
        CHECK(deaths == 1 && live_objects == 0);
        CHECK(reader.try_retire(new Tracked(10, &deaths)));
        CHECK(reused.try_retire(new Tracked(11, &deaths)));
        CHECK(reader.try_retire(static_cast<Tracked*>(nullptr)));
    }
    CHECK(live_objects == 2);
    CHECK(domain.reclaim_all());
    CHECK(domain.reclaim_all());
    CHECK(deaths == 3 && live_objects == 0);
    {
        Domain automatic(1);
        auto thread = automatic.register_thread();
        CHECK(thread.try_retire(new Tracked(12, &deaths)));
    }
    CHECK(deaths == 4 && live_objects == 0);
}

template<class Domain>
void cell_contract() {
    Domain domain(2), other(1);
    using Cell = hpr::ReadMostlyCell<Tracked, Domain>;
    expect_throw<std::invalid_argument>([&] { Cell empty(domain, nullptr); });
    {
        Cell cell(domain, std::make_unique<Tracked>(1));
        auto reader = domain.register_thread();
        auto writer = domain.register_thread();
        auto wrong = other.register_thread();
        auto next = std::make_unique<Tracked>(2);
        expect_throw<std::invalid_argument>([&] { (void)cell.read(wrong); });
        expect_throw<std::invalid_argument>([&] { (void)cell.try_store(wrong, next); });
        {
            auto old = cell.read(reader);
            CHECK(cell.try_store(writer, next));
            CHECK(!next);
            expect_throw<std::invalid_argument>([&] { (void)cell.try_store(writer, next); });
            writer.scan();
            CHECK(live_objects == 2);
            CHECK(old->value == 1);
            CHECK((*cell.read(writer)).value == 2);
        }
        writer.scan();
        CHECK(live_objects == 1);
    }
    CHECK(domain.reclaim_all());
    CHECK(live_objects == 0);
}

void selective_hazards() {
    hpr::HazardDomain domain(2);
    auto reader = domain.register_thread();
    auto writer = domain.register_thread();
    std::atomic<Tracked*> source{new Tracked(42)};
    hpr::HazardGuard guard(reader);
    auto* first = guard.protect(source);
    CHECK(writer.try_retire(source.exchange(nullptr)));
    for (int i = 0; i < 1000; ++i) CHECK(writer.try_retire(new Tracked(i)));
    writer.scan();
    CHECK(live_objects == 1 && first->value == 42);
    CHECK(guard.protect(source) == nullptr);
    writer.scan();
    CHECK(live_objects == 0);
}

void epoch_backpressure() {
    using Domain = hpr::EpochDomain;
    Domain domain(2);
    {
        hpr::ReadMostlyCell<Tracked, Domain> cell(domain, std::make_unique<Tracked>(0));
        auto reader = domain.register_thread();
        auto writer = domain.register_thread();
        std::unique_ptr<Tracked> pending;
        int published = 0;
        {
            const auto old = cell.read(reader);
            for (std::size_t i = 0; i <= 3 * Domain::entries_per_bag; ++i) {
                pending = std::make_unique<Tracked>(published + 1);
                if (!cell.try_store(writer, pending)) break;
                ++published;
            }
            CHECK(published > 0);
            CHECK(pending && pending->value == published + 1);
            CHECK(cell.read(writer)->value == published);
            CHECK(!cell.try_store(writer, pending));
            CHECK(live_objects == published + 2);
            CHECK(old->value == 0);
        }
        writer.scan();
        CHECK(live_objects == 2);
        CHECK(cell.try_store(writer, pending));
        writer.scan();
        CHECK(live_objects == 1);
        CHECK(cell.read(reader)->value == published + 1);
    }
    CHECK(domain.reclaim_all());
    CHECK(live_objects == 0);
}

void epoch_bag_reuse() {
    hpr::EpochDomain domain(2);
    auto writer = domain.register_thread();
    auto helper = domain.register_thread();
    for (int i = 0; i < 40; ++i) {
        CHECK(writer.try_retire(new Tracked(i)));
        helper.scan(); // Advance twice while leaving the writer's list alone.
        CHECK(live_objects <= 3);
    }
    writer.scan();
    CHECK(live_objects == 0);
}

template<class Domain>
void common_tests() {
    cross_thread_protection<Domain>();
    registry_and_shutdown<Domain>();
    cell_contract<Domain>();
}

} // namespace

int main() {
    common_tests<hpr::HazardDomain>();
    common_tests<hpr::EpochDomain>();
    selective_hazards();
    epoch_backpressure();
    epoch_bag_reuse();
    CHECK(live_objects == 0);
    std::puts("reclamation checks passed, live_objects=0");
}
