#include "test_support.hpp"
#include "draft_promo/sim_backend.hpp"

namespace {

struct Memory {
    std::uint32_t value{};
    std::uint32_t reads{};

    static void write(void* context, dp::Access access) noexcept {
        static_cast<Memory*>(context)->value = access.expert;
    }

    static void read(void* context, dp::Access access) noexcept {
        auto& memory = *static_cast<Memory*>(context);
        CHECK(memory.value == access.expert);
        ++memory.reads;
    }
};

} // namespace

int main() {
    using dp::SlotState;
    using dp::Status;
    dp::SimBackend backend;
    Memory memory;
    dp::PromotionManager manager(backend, {1, 1, 3, 0, 2});
    const dp::Work copy{Memory::write, &memory, 5};
    const dp::Work read{Memory::read, &memory, 3};
    const auto info = [&] { return manager.inspect(0, 0).value(); };
    CHECK(info().state == SlotState::Empty);
    CHECK(manager.try_read(0, 7, read).status == Status::NotFound);
    const auto promotion = manager.try_promote(0, 7, copy);
    CHECK(promotion.status == Status::Submitted && promotion.slot == 0);
    CHECK(promotion.fence.stream == dp::Stream::Transfer);
    CHECK(info().state == SlotState::Promoting);
    CHECK(manager.try_promote(0, 7, copy).status == Status::AlreadyPresent);
    CHECK(manager.try_promote(0, 8, copy).status == Status::Busy);
    CHECK(manager.evict(0, 7) == Status::NotReady);
    CHECK(backend.advance_to(4));
    CHECK(!backend.signaled(promotion.fence));
    CHECK(manager.try_read(0, 7, read).status == Status::NotReady);
    CHECK(memory.value == 0);
    CHECK(backend.advance_to(5));
    CHECK(backend.signaled(promotion.fence));
    CHECK(info().state == SlotState::Ready && memory.value == 7);

    const auto first = manager.try_read(0, 7, read);
    const auto second = manager.try_read(0, 7, read);
    CHECK(first.status == Status::Submitted && second.status == Status::Submitted);
    CHECK(first.fence.stream == dp::Stream::Compute);
    CHECK(manager.try_read(0, 7, read).status == Status::ReadLimit);
    CHECK(info().state == SlotState::Reading && info().readers == 2);
    CHECK(manager.try_promote(0, 8, copy).status == Status::Busy);
    CHECK(backend.wait(first.fence));
    CHECK(info().readers == 1 && memory.reads == 1);
    const auto third = manager.try_read(0, 7, read); // Wrap the two-entry read ring.
    CHECK(third.status == Status::Submitted);
    CHECK(manager.evict(0, 7) == Status::EvictPending);
    CHECK(manager.evict(0, 7) == Status::EvictPending);
    CHECK(info().state == SlotState::EvictPending && info().readers == 2);
    CHECK(manager.try_read(0, 7, read).status == Status::EvictPending);
    CHECK(manager.try_promote(0, 7, copy).status == Status::EvictPending);
    CHECK(backend.wait(second.fence));
    CHECK(info().readers == 1 && memory.reads == 2);
    CHECK(manager.try_promote(0, 8, copy).status == Status::Busy);
    CHECK(backend.wait(third.fence));
    manager.poll();
    CHECK(info().state == SlotState::Empty && memory.reads == 3);
    CHECK(manager.evict(0, 7) == Status::NotFound);

    const auto replacement = manager.try_promote(0, 8, copy);
    CHECK(backend.wait(replacement.fence));
    CHECK(manager.try_read(0, 7, read).status == Status::NotFound);
    CHECK(backend.wait(manager.try_read(0, 8, read).fence));
    CHECK(info().state == SlotState::Ready && info().readers == 0);
    CHECK(manager.evict(0, 8) == Status::Evicted);
    CHECK(memory.value == 8 && memory.reads == 4);
    CHECK(manager.promotions_used(0) == 2);
}
