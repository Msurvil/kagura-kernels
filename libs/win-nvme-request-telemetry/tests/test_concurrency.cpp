#include "check.hpp"
#include "nvme_telemetry/ring.hpp"

#include <array>
#include <barrier>
#include <thread>

using namespace nvme_telemetry;

namespace {

constexpr unsigned producers = 4;
constexpr unsigned per_thread = 16'384;
constexpr unsigned total = producers * per_thread;

IoRequestRecord pattern(std::uint64_t id) {
    auto r = test::request(id, id * 101, id % 19);
    r.bytes = static_cast<std::uint32_t>(id * 31);
    r.lane = static_cast<std::uint16_t>(id / per_thread);
    r.layer = static_cast<std::uint16_t>(id);
    r.subblocks = static_cast<std::uint32_t>(id + 1);
    return r;
}

void run(std::size_t capacity, OverflowPolicy policy, bool concurrent_drain) {
    IoTelemetryRing ring(capacity, policy);
    std::barrier gate(producers + 1);
    std::atomic<unsigned> remaining{producers};
    std::array<unsigned, producers> failures{};
    std::array<std::thread, producers> threads;
    for (unsigned p = 0; p < producers; ++p) {
        threads[p] = std::thread([&, p] {
            gate.arrive_and_wait();
            for (unsigned i = 0; i < per_thread; ++i) {
                if (!ring.try_push(pattern(p * per_thread + i))) ++failures[p];
            }
            remaining.fetch_sub(1);
        });
    }

    std::vector<bool> seen(total);
    std::size_t drained = 0;
    const auto check_records = [&](const std::vector<IoRequestRecord>& records, bool consuming) {
        CHECK(records.size() <= capacity);
        std::array<std::uint64_t, producers> next{};
        for (const auto& r : records) {
            CHECK(r.request_id < total && r == pattern(r.request_id));
            CHECK(r.request_id >= next[r.lane]);
            next[r.lane] = r.request_id + 1;
            const auto id = static_cast<std::size_t>(r.request_id);
            CHECK(!seen[id]);
            if (consuming) {
                seen[id] = true;
                ++drained;
            }
        }
    };

    gate.arrive_and_wait();
    if (concurrent_drain) {
        do {
            check_records(ring.snapshot(), false);
            check_records(ring.drain(), true);
            std::this_thread::yield();
        } while (remaining.load() != 0);
    }
    for (auto& thread : threads) thread.join();
    check_records(ring.drain(), true);
    CHECK(ring.snapshot().empty());
    std::size_t rejected = 0;
    for (const auto n : failures) rejected += n;
    CHECK(rejected == ring.dropped());
    CHECK(drained + ring.overwritten() + ring.dropped() == total);
    if (policy == OverflowPolicy::drop_newest) CHECK(ring.overwritten() == 0);
    if (capacity == total) CHECK(drained == total);
    if (!concurrent_drain) CHECK(drained == capacity);
}

} // namespace

int main() {
    run(total, OverflowPolicy::overwrite_oldest, false);
    run(17, OverflowPolicy::overwrite_oldest, false);
    run(1, OverflowPolicy::drop_newest, false);
    run(31, OverflowPolicy::overwrite_oldest, true);
    run(31, OverflowPolicy::drop_newest, true);
}
