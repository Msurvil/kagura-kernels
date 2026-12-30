#include "check.hpp"
#include "../bench/storm.hpp"

int main() {
    const auto m = storm::simulate();
    CHECK(m == storm::simulate());
    CHECK(m.arrivals == 8600 && m.arrivals == m.completed + m.rejected);
    CHECK(m.rejected > 0 && m.max_retry > 0);
    CHECK(m.peak_pages <= storm::page_limit && m.peak_queue == storm::queue_limit);
    CHECK(m.pauses > 0);
    CHECK(m.recovery > 0 && m.recovery <= 150);
    CHECK(m.p99_latency <= 80 && m.max_latency <= 120);
    CHECK(m.outside_spike_rejects == 0);
    return 0;
}
