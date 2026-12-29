#include "check.hpp"
#include <ngram/ring.hpp>

using namespace ngram;

static StageWork begin_stage(TwoLayerPrefetchRing& ring, Layer layer) {
    auto r = ring.try_read(layer).value();
    CHECK(r.done.signal());
    return ring.try_stage(layer).value();
}

static void prepare(TwoLayerPrefetchRing& ring, Layer layer) {
    auto s = begin_stage(ring, layer);
    CHECK(s.done.signal());
}

int main() {
    SimBackend time;
    TwoLayerPrefetchRing ring(time, 5, 16);

    prepare(ring, 10);
    auto compute = ring.try_consume(10).value();
    prepare(ring, 11);
    auto stage = begin_stage(ring, 12);
    CHECK(ring.try_read(13)->done.signal());
    auto read = ring.try_read(14).value();
    CHECK(!ring.try_consume(14));
    CHECK(ring.metrics().occupied == 5);
    CHECK(ring.flush() == 5 && ring.flush() == 0);
    CHECK(ring.metrics().occupied == 3);
    CHECK(ring.slot(compute.slot).discarding && ring.slot(stage.slot).discarding);
    CHECK(ring.slot(read.slot).discarding);
    CHECK(!ring.try_consume(11) && !ring.try_stage(13));
    CHECK(!ring.discard(14));

    // Reissue a layer while its stale read is still in flight.
    auto replacement = ring.try_read(14).value();
    CHECK(replacement.slot != read.slot);
    replacement.host[0] = std::byte{6};
    read.host[0] = std::byte{9};
    CHECK(read.done.signal(3) && stage.done.signal(7) && compute.done.signal(13));
    CHECK(read.done.wait() && !ring.try_stage(14));
    CHECK(replacement.done.signal());
    auto corrected = ring.try_stage(14).value();
    CHECK(corrected.slot == replacement.slot && corrected.host[0] == std::byte{6});
    CHECK(corrected.done.signal());
    CHECK(stage.done.wait());
    CHECK(!ring.try_consume(12));
    CHECK(ring.metrics().occupied == 2);
    CHECK(compute.done.wait());
    CHECK(ring.metrics().occupied == 1);

    prepare(ring, 15);
    prepare(ring, 16);
    CHECK(ring.skip_to(0) == 0);
    CHECK(ring.skip_to(15) == 1 && ring.skip_to(15) == 0);
    CHECK(!ring.try_consume(14));
    CHECK(ring.discard(16) && !ring.discard(16));
    auto kept = ring.try_consume(15).value();
    CHECK(kept.done.signal());
    CHECK(ring.metrics().occupied == 0 && ring.metrics().discarded == 7);

    for (int round = 0; round < 1000; ++round) {
        for (Layer layer = 0; layer < ring.depth(); ++layer) {
            prepare(ring, layer);
        }
        CHECK(ring.flush() == ring.depth());
        CHECK(ring.metrics().occupied == 0);
    }
}
