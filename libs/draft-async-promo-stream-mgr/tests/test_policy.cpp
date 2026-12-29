#include "test_support.hpp"
#include "draft_promo/sim_backend.hpp"

int main() {
    using dp::Status;
    dp::SimBackend backend;
    dp::PromotionManager manager(backend, {2, 2, 1, 2});
    const auto submit = [&](std::uint32_t layer, std::uint32_t expert) {
        return manager.try_promote(layer, expert, test::idle());
    };
    CHECK(manager.round() == 0 && !manager.begin_round(0));
    CHECK(submit(0, 10).slot == 0);
    CHECK(submit(0, 10).status == Status::AlreadyPresent);
    CHECK(submit(0, 11).status == Status::BudgetExhausted);
    CHECK(submit(1, 10).slot == 0);
    CHECK(manager.promotions_used(0) == 1 && manager.promotions_used(1) == 1);
    CHECK(backend.advance_to(2));
    CHECK(manager.begin_round(1));
    CHECK(submit(0, 11).slot == 1);
    CHECK(!manager.begin_round(1) && !manager.begin_round(0));
    CHECK(manager.promotions_used(0) == 1 && manager.promotions_used(1) == 0);
    CHECK(manager.evict(0, 10) == Status::CoolingDown);
    CHECK(backend.advance_to(3));
    CHECK(manager.begin_round(2));
    CHECK(manager.evict(0, 11) == Status::CoolingDown);
    CHECK(submit(0, 12).slot == 0);
    CHECK(manager.evict(1, 10) == Status::Evicted);
    CHECK(manager.try_read(0, 10, test::idle()).status == Status::NotFound);
    CHECK(backend.advance_to(4));
    CHECK(manager.begin_round(6));
    CHECK(submit(0, 13).slot == 1); // Oldest eligible slot, even with a higher index.
    CHECK(manager.begin_round(10));
    CHECK(backend.advance_to(5));
    CHECK(manager.inspect(0, 1)->ready_round == 10); // In-flight rounds did not count.
    CHECK(manager.evict(0, 13) == Status::CoolingDown);
    CHECK(submit(0, 14).slot == 0);
    CHECK(backend.advance_to(6));
    CHECK(manager.begin_round(11));
    CHECK(submit(0, 15).status == Status::CoolingDown);
    CHECK(manager.promotions_used(0) == 0);
    CHECK(manager.begin_round(12));
    CHECK(submit(0, 15).slot == 0); // Ready in the same round, lowest index wins.

    dp::SimBackend limited(1);
    dp::PromotionManager other(limited, {2, 1, 2, 0});
    CHECK(limited.wait(other.try_promote(0, 1, test::idle()).fence));
    const auto busy = other.try_promote(1, 2, test::idle(20));
    CHECK(other.try_promote(0, 3, test::idle()).status == Status::BackendRejected);
    CHECK(other.promotions_used(0) == 1 && other.inspect(0, 0)->expert == 1);
    const auto read = other.try_read(0, 1, test::idle());
    CHECK(read.status == Status::Submitted);
    CHECK(other.try_read(0, 1, test::idle()).status == Status::BackendRejected);
    CHECK(other.inspect(0, 0)->readers == 1);
    CHECK(limited.wait(busy.fence));
    CHECK(other.try_promote(0, 3, test::idle()).status == Status::Submitted);
    CHECK(other.promotions_used(0) == 2);
}
