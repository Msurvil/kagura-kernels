#include "check.hpp"
#include <ngram/ring.hpp>

#include <algorithm>
#include <type_traits>

using namespace ngram;

static_assert(!std::is_same_v<HostIoEvent, DeviceStageEvent>);
static_assert(!std::is_same_v<DeviceStageEvent, ComputeDoneEvent>);

int main() {
    SimBackend time;
    TwoLayerPrefetchRing ring(time, 3, 32);
    CHECK(ring.depth() == 3 && ring.bytes_per_slot() == 32);
    CHECK(ring.slot(0).state == SlotState::Free);
    auto read = ring.try_read(4).value();
    CHECK(read.slot == 0 && read.host.size() == 32);
    CHECK(ring.slot(0).state == SlotState::Reading);
    CHECK(!ring.try_read(4) && !ring.try_stage(4));
    CHECK(!ring.try_consume(4));
    std::fill(read.host.begin(), read.host.end(), std::byte{42});
    CHECK(read.done.signal(5));
    CHECK(time.advance(4));
    CHECK(!ring.try_stage(4) && !ring.try_consume(4));
    CHECK(read.done.wait());
    CHECK(time.now() == 5 && ring.slot(0).state == SlotState::ReadDone);

    auto stage = ring.try_stage(4).value();
    CHECK(stage.host.data() != stage.device.data());
    CHECK(stage.host[31] == std::byte{42});
    std::copy(stage.host.begin(), stage.host.end(), stage.device.begin());
    CHECK(ring.slot(0).state == SlotState::Staging);
    CHECK(!ring.try_stage(4) && !ring.try_consume(4));
    CHECK(stage.done.signal(3) && stage.done.wait());
    CHECK(ring.slot(0).state == SlotState::Ready);
    CHECK(!ring.try_stage(4));

    auto compute = ring.try_consume(4).value();
    CHECK(compute.device[0] == std::byte{42} && !ring.try_consume(4));
    CHECK(compute.done.signal(10));
    auto next = ring.try_read(5).value();
    CHECK(next.done.signal());
    auto transfer = ring.try_stage(5).value();
    auto future = ring.try_read(6).value();
    CHECK(ring.slot(0).state == SlotState::Consuming);
    CHECK(ring.slot(1).state == SlotState::Staging);
    CHECK(ring.slot(2).state == SlotState::Reading);
    CHECK(transfer.done.signal(4) && future.done.signal(6));
    CHECK(time.advance(9));
    CHECK(!ring.try_read(7));
    CHECK(compute.done.wait());
    CHECK(ring.slot(0).state == SlotState::Free);

    auto reused = ring.try_read(7).value();
    CHECK(reused.slot == 0 && reused.host.data() == read.host.data());
    CHECK(!compute.done.signal() && !stage.done.signal() && !read.done.signal());
    CHECK(!reused.done.ready() && compute.done.ready());
    CHECK(reused.done.signal());
    auto hit = ring.try_consume(5).value();
    CHECK(hit.done.signal());
    CHECK(ring.flush() == 2);
    const auto m = ring.metrics();
    CHECK(m.elapsed_cycles == 18 && m.stall_cycles == 8);
    CHECK(m.consumptions == 2 && m.prefetch_hits == 1 && m.hit_rate() == 0.5);
    CHECK(m.peak_occupied == 3 && m.occupied == 0);
    CHECK(test::near(m.buffer_utilization, 38.0 / 54.0));
    CHECK(test::near(m.stall_fraction(), 8.0 / 18.0));
}
