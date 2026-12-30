#include "support.hpp"

namespace pr = prefix_router;

int main() {
    pr::PrefixBatchRouter router(test::config());
    std::array<pr::Token, 4> prompt{7, 8, 9, 10};
    CHECK(router.enqueue({1, prompt, 5}, 10) == pr::Status::ok);
    prompt.fill(0); // The caller may immediately recycle the input.
    test::add(router, 2, {7, 8, 9, 11}, 11);
    test::add(router, 3, {7, 1}, 12);
    pr::Score s;
    CHECK(router.score(1, 15, s));
    CHECK((s == pr::Score{3, 0, 5, 5, 0}));
    CHECK(router.waiting() == 3 && router.active() == 0);
    CHECK(router.complete(1) == pr::Status::not_active);

    const auto a = test::take(router, 16);
    CHECK(a.id == 1 && a.prefill_tokens == 4);
    CHECK(!router.score(1, 16, s));
    CHECK(router.enqueue({1, prompt}, 16) == pr::Status::duplicate_id);
    CHECK(router.waiting() == 2 && router.active() == 1);
    CHECK(router.score(2, 17, s));
    CHECK((s == pr::Score{3, 15, 6, 0, 3}));
    test::done(router, 1);
    CHECK(router.score(2, 17, s) && s.kv_eviction_risk == 16);
    CHECK(router.complete(1) == pr::Status::unknown_id);

    std::array<pr::Dispatch, 4> batch{};
    const auto result = router.dispatch(18, batch);
    CHECK(result.status == pr::Status::ok && result.count == 2);
    CHECK(batch[0].id == 2 && batch[0].prefill_tokens == 1);
    CHECK(batch[1].id == 3 && batch[1].prefill_tokens == 1);
    CHECK(router.waiting() == 0 && router.active() == 2);
    test::done(router, 3);
    test::done(router, 2);
    test::add(router, 1, {7, 8, 9, 10}, 19);
    CHECK(test::take(router, 19).prefill_tokens == 0);
    test::done(router, 1);
    CHECK(router.resident_tokens() == 6);
    CHECK(router.dispatch(19, batch).count == 0);
    const auto& stats = router.statistics();
    CHECK(stats.admitted == 4 && stats.dispatched == 4 && stats.completed == 4);
    CHECK(stats.prompt_tokens == 14 && stats.reused_tokens == 8);
    CHECK(stats.requests_with_hits == 3 && stats.max_observed_wait_ms == 7);
    return 0;
}
