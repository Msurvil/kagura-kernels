#include "check.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <thread>

using namespace admission;

int main() {
    constexpr std::size_t workers = 8;
    std::barrier sync(static_cast<std::ptrdiff_t>(workers));
    auto c = test::config();
    c.max_queue_depth = 2;
    c.high_watermark = 65;
    c.low_watermark = 45;
    c.burst_tokens = 1000000;
    Controller ctrl(c);
    const auto shared = ctrl.try_admit({Priority::Batch, 10}, 0);
    std::atomic<int> releases{0};
    std::array<std::thread, workers> threads;
    for (std::size_t id = 0; id < workers; ++id) {
        threads[id] = std::thread([&, id] {
            sync.arrive_and_wait();
            if (ctrl.release(shared.ticket, 0)) {
                ++releases;
            }
            sync.arrive_and_wait();
            const auto first = ctrl.try_admit({Priority::Batch, 14, 10}, 0);
            sync.arrive_and_wait();
            const auto full = ctrl.snapshot();
            CHECK(full.active_reqs == 4 && full.queued == 2 && full.rejected == 2);
            CHECK(full.active_pages == 56 && full.reserved_output_pages == 40);
            sync.arrive_and_wait();
            if (first.outcome != Outcome::RejectedRetryAfter) {
                CHECK(ctrl.release(first.ticket, 0));
            }
            sync.arrive_and_wait();

            for (Millis step = 1; step <= 10000; ++step) {
                const auto p = static_cast<Priority>((step + id) % 3);
                const auto a = ctrl.try_admit({p, 14, 10}, step);
                if (a.outcome == Outcome::RejectedRetryAfter) {
                    CHECK(a.wait_ms > 0);
                    continue;
                }
                CHECK(a.outcome == Outcome::Queued || a.outcome == Outcome::Admitted);
                if (ctrl.grow(a.ticket, 10, step)) {
                    CHECK(ctrl.inspect(a.ticket).pages == 24);
                }
                const auto s = ctrl.snapshot();
                CHECK(s.active_reqs <= c.max_concurrency && s.paused <= c.max_concurrency);
                CHECK(s.queued <= c.max_queue_depth && s.peak_kv_pages <= c.max_kv_pages);
                CHECK(s.active_pages + s.reserved_output_pages <= c.max_kv_pages);
                CHECK(ctrl.release(a.ticket, step));
                CHECK(!ctrl.release(a.ticket, step));
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    CHECK(releases == 1);
    const auto s = ctrl.snapshot();
    CHECK(s.queued == 0 && s.paused == 0 && s.active_reqs == 0);
    CHECK(s.active_pages == 0 && s.reserved_output_pages == 0);
    CHECK(s.peak_queue_depth == c.max_queue_depth && s.peak_kv_pages == 96);
    CHECK(s.available_millitokens <= std::uint64_t{c.burst_tokens} * 1000);
    return 0;
}
