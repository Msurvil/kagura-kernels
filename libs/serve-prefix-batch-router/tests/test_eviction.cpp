#include "support.hpp"

namespace pr = prefix_router;

int main() {
    auto cfg = test::config(pr::Policy::FCFS);
    cfg.kv_capacity_tokens = 4;
    pr::PrefixBatchRouter cache(cfg);
    const std::array<pr::Token, 3> a{1, 2, 3};
    const std::array<pr::Token, 2> b{8, 9};
    test::warm(cache, {1, 2, 3});
    test::warm(cache, {8, 9});
    CHECK(cache.cached_prefix(a) == 2 && cache.cached_prefix(b) == 2);
    CHECK(cache.statistics().evicted_tokens == 1);
    test::warm(cache, {1, 2, 7});
    CHECK(cache.cached_prefix(a) == 2 && cache.cached_prefix(b) == 1);
    CHECK(cache.resident_tokens() == 4);

    // A queued consumer protects the older branch, even from a newer one.
    pr::PrefixBatchRouter demand(cfg);
    test::warm(demand, {1, 2});
    test::warm(demand, {8, 9});
    test::add(demand, 1, {4, 5});
    test::add(demand, 2, {1, 2, 3});
    CHECK(test::take(demand).id == 1);
    CHECK(demand.cached_prefix(a) == 2 && demand.cached_prefix(b) == 0);
    CHECK(test::take(demand).prefill_tokens == 1);

    // Two active users outweigh a new admission competing for the only slot.
    cfg.kv_capacity_tokens = 1;
    pr::PrefixBatchRouter active(cfg);
    test::add(active, 1, {8, 9});
    test::add(active, 2, {8, 9});
    test::add(active, 3, {1, 2});
    CHECK(test::take(active).prefill_tokens == 2);
    pr::Score s;
    CHECK(active.score(2, 0, s));
    CHECK(s.shared_prefix_tokens == 2 && s.resident_prefix_tokens == 1);
    CHECK(test::take(active).prefill_tokens == 1);
    CHECK(test::take(active).id == 3);
    CHECK(active.cached_prefix(b) == 1 && active.cached_prefix(a) == 0);
    test::done(active, 1);
    test::done(active, 2);
    test::done(active, 3);
    test::warm(active, {1, 2});
    CHECK(active.cached_prefix(a) == 1 && active.cached_prefix(b) == 0);

    cfg.kv_capacity_tokens = 0;
    pr::PrefixBatchRouter disabled(cfg);
    test::warm(disabled, {1, 2, 3});
    test::warm(disabled, {1, 2, 3});
    CHECK(disabled.resident_tokens() == 0 && disabled.statistics().reused_tokens == 0);
    return 0;
}
