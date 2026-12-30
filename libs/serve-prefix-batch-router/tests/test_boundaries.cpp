#include "support.hpp"

#include <limits>
#include <stdexcept>

namespace pr = prefix_router;

namespace test {
template<class Error = std::invalid_argument>
void rejects(pr::Config cfg) {
    try {
        pr::PrefixBatchRouter router(cfg);
        CHECK(false);
    } catch (const Error&) {
    }
}
} // namespace test

int main() {
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    constexpr auto largest = std::numeric_limits<std::uint32_t>::max();
    auto cfg = test::config();
    cfg.max_requests = 0;
    test::rejects(cfg);
    cfg.max_requests = 2;
    cfg.guaranteed_batch_size = 0;
    test::rejects(cfg);
    cfg.guaranteed_batch_size = 1;
    cfg.dispatch_interval_ms = 0;
    test::rejects(cfg);
    cfg.dispatch_interval_ms = top;
    cfg.max_wait_ms = top;
    test::rejects(cfg);
    cfg = test::config(pr::Policy::FCFS);
    cfg.max_prompt_tokens = largest;
    cfg.max_requests = largest;
    cfg.kv_capacity_tokens = largest;
    test::rejects<std::length_error>(cfg);
    test::rejects(test::config(static_cast<pr::Policy>(99)));

    cfg = {pr::Policy::PrefixAwareFair, 2, 2, 2, 2, 1, 2};
    pr::PrefixBatchRouter router(cfg);
    const std::array<pr::Token, 3> long_prompt{0, largest, 1};
    CHECK(router.enqueue({99, long_prompt}, top) == pr::Status::prompt_too_long);
    test::add(router, 0, {0, largest}, top - 2);
    CHECK(router.enqueue({0, {}}, top) == pr::Status::duplicate_id);
    test::add(router, top, {}, top - 1);
    CHECK(router.enqueue({42, {}}, top) == pr::Status::full);
    CHECK(router.enqueue({42, {}}, 0) == pr::Status::clock_regression);
    CHECK(router.dispatch(top, {}).status == pr::Status::insufficient_batch);
    std::array<pr::Dispatch, 2> out{};
    CHECK(router.dispatch(0, out).status == pr::Status::clock_regression);
    CHECK(router.waiting() == 2 && router.active() == 0);
    pr::Score score{};
    CHECK(!router.score(0, 0, score) && !router.score(42, top, score));
    CHECK(router.dispatch(top, out).count == 2);
    CHECK(out[0].id == 0 && out[0].score.wait_age_ms == 2);
    CHECK(out[1].id == top && !out[1].prefill_tokens);
    CHECK(router.cached_prefix(long_prompt) == 2);
    CHECK(router.enqueue({42, {}}, top) == pr::Status::full);
    test::done(router, 0);
    test::done(router, top);

    cfg = {pr::Policy::PrefixAwareFair, 1, 0, 0, top, top, 1};
    pr::PrefixBatchRouter empty(cfg);
    test::add(empty, top, {});
    CHECK(test::take(empty, top).score.wait_age_ms == top);
    test::done(empty, top);
    CHECK(empty.statistics().late_dispatches == 0 && empty.resident_tokens() == 0);
    return 0;
}
