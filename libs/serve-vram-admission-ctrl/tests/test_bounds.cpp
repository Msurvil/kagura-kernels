#include "check.hpp"

#include <stdexcept>

using namespace admission;

namespace test {

void invalid_config(Config c, SwapHooks hooks = {}) {
    try {
        Controller ctrl(c, hooks);
    } catch (const std::invalid_argument&) {
        return;
    }
    CHECK(false);
}

void validate() {
    auto c = test::config();
    c.max_concurrency = 0;
    test::invalid_config(c);
    c = test::config();
    c.max_queue_depth = UINT32_MAX;
    test::invalid_config(c);
    c = test::config();
    c.high_watermark = c.low_watermark;
    test::invalid_config(c);
    c = test::config();
    c.high_watermark = c.max_kv_pages + 1;
    test::invalid_config(c);
    c = test::config();
    c.low_watermark = 0;
    test::invalid_config(c);
    c = test::config();
    c.aging_interval_ms = 0;
    test::invalid_config(c);
    c = test::config();
    c.burst_tokens = 0;
    test::invalid_config(c);
    c = test::config();
    c.tokens_per_second = 0;
    test::invalid_config(c);
    c = test::config();
    c.service_time_ms = 0;
    test::invalid_config(c);
    test::invalid_config(test::config(), {nullptr, [](void*, Ticket, View) noexcept {}, nullptr});

    Controller ctrl(test::config());
    for (auto r : {Request{}, Request{Priority::Background, 0, 101},
                   Request{Priority::Batch, 1, 0, 65}, Request{Priority::Batch, 1, 0, 0},
                   Request{static_cast<Priority>(200), 1}}) {
        const auto bad = ctrl.try_admit(r, 0);
        CHECK(bad.outcome == Outcome::InvalidRequest && bad.ticket == Ticket{});
    }
    CHECK(ctrl.snapshot().rejected == 0 && ctrl.snapshot().queued == 0);
    CHECK(!ctrl.release({}, 0) && !ctrl.shrink({}, 0, 0) && !ctrl.grow({}, 1, 0));
}

} // namespace test

int main() {
    test::validate();
    auto c = test::config();
    c.max_kv_pages = UINT32_MAX;
    c.high_watermark = UINT32_MAX - 1;
    c.low_watermark = UINT32_MAX - 2;
    c.burst_tokens = UINT32_MAX;
    c.tokens_per_second = UINT32_MAX;
    Controller ctrl(c);
    CHECK(ctrl.try_admit({Priority::Batch, UINT32_MAX, 1}, 0).outcome == Outcome::InvalidRequest);
    const auto a = ctrl.try_admit({Priority::Interactive, 0, UINT32_MAX, UINT32_MAX}, 0);
    CHECK(a.outcome == Outcome::Admitted && ctrl.snapshot().available_millitokens == 0);
    CHECK(ctrl.grow(a.ticket, UINT32_MAX, 0));
    CHECK(!ctrl.grow(a.ticket, UINT32_MAX, 0));
    CHECK(!ctrl.grow(a.ticket, 1, 0));
    CHECK(ctrl.snapshot().active_pages == UINT32_MAX);
    CHECK(ctrl.snapshot().peak_kv_pages == UINT32_MAX);
    const auto b = ctrl.try_admit({Priority::Batch, 1, 0, UINT32_MAX}, 0);
    CHECK(b.outcome == Outcome::Queued && b.wait_ms == 1000);
    CHECK(ctrl.shrink(a.ticket, 1, 999));
    CHECK(ctrl.inspect(b.ticket).state == State::Queued);
    ctrl.tick(1000);
    CHECK(ctrl.inspect(b.ticket).state == State::Active);
    CHECK(ctrl.snapshot().active_pages == UINT32_MAX);
    ctrl.tick(UINT64_MAX);
    CHECK(ctrl.snapshot().available_millitokens == std::uint64_t{UINT32_MAX} * 1000);
    CHECK(ctrl.release(a.ticket, UINT64_MAX) && ctrl.release(b.ticket, UINT64_MAX));
    return 0;
}
