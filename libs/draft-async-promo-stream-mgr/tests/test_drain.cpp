#include "test_support.hpp"
#include "draft_promo/cpu_backend.hpp"
#include "draft_promo/sim_backend.hpp"

namespace {

struct Counts {
    unsigned copies{};
    unsigned reads{};
};

void exercise(dp::StreamEventBackend& backend) {
    Counts counts;
    const dp::Work copy{[](void* p, dp::Access) noexcept {
        ++static_cast<Counts*>(p)->copies;
    }, &counts, 5};
    const dp::Work read{[](void* p, dp::Access) noexcept {
        ++static_cast<Counts*>(p)->reads;
    }, &counts, 9};
    dp::Fence last;
    {
        dp::PromotionManager manager(backend, {2, 1, 1, 0});
        CHECK(manager.begin_round(42));
        CHECK(backend.wait(manager.try_promote(0, 1, copy).fence));
        CHECK(manager.try_read(0, 1, read).status == dp::Status::Submitted);
        const auto a = manager.try_read(0, 1, read);
        CHECK(a.status == dp::Status::Submitted);
        const auto status = manager.evict(0, 1);
        CHECK(status == dp::Status::EvictPending || status == dp::Status::Evicted);
        const auto b = manager.try_promote(1, 2, copy);
        CHECK(b.status == dp::Status::Submitted);
        manager.flush_and_drain();
        CHECK(backend.signaled(a.fence) && backend.signaled(b.fence));
        CHECK(counts.copies == 2 && counts.reads == 2);
        CHECK(manager.round() == 0);
        for (unsigned layer = 0; layer < 2; ++layer) {
            CHECK(manager.promotions_used(layer) == 0);
            CHECK(manager.inspect(layer, 0)->state == dp::SlotState::Empty);
            CHECK(manager.inspect(layer, 0)->readers == 0);
        }
        manager.flush_and_drain();
        CHECK(manager.try_read(1, 2, read).status == dp::Status::NotFound);
        last = manager.try_promote(0, 1, copy).fence;
        CHECK(last.sequence > b.fence.sequence);
    }
    CHECK(backend.signaled(last) && counts.copies == 3 && counts.reads == 2);
}

} // namespace

int main() {
    dp::SimBackend sim;
    ::exercise(sim);
    CHECK(sim.now() == 28);
    dp::CpuBackend cpu;
    ::exercise(cpu);
}
