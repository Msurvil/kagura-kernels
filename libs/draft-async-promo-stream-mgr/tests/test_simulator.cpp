#include "test_support.hpp"
#include "draft_promo/sim_backend.hpp"

#include <array>

namespace {

struct Log {
    dp::SimBackend& clock;
    std::array<std::uint32_t, 6> ids{};
    std::array<std::uint64_t, 6> ticks{};
    std::size_t size{};

    static void record(void* context, dp::Access access) noexcept {
        auto& log = *static_cast<Log*>(context);
        CHECK(log.size < log.ids.size());
        log.ids[log.size] = access.expert;
        log.ticks[log.size++] = log.clock.now();
    }
};

} // namespace

int main() {
    using dp::Stream;
    dp::SimBackend clock(2);
    Log log{clock};
    const auto post = [&](Stream stream, std::uint32_t id, std::uint64_t ticks) {
        return clock.try_submit(stream, {{0, 0, id, 0}, {Log::record, &log, ticks}});
    };
    const auto transfer = post(Stream::Transfer, 1, 5);
    const auto compute = post(Stream::Compute, 2, 2);
    const auto tied = post(Stream::Compute, 3, 3);
    const auto later = post(Stream::Transfer, 4, 1);
    CHECK(!post(Stream::Transfer, 99, 5));
    CHECK(!post(Stream::Compute, 99, 5));
    CHECK(clock.wait(compute) && clock.now() == 2);
    CHECK(!clock.signaled(transfer));
    CHECK(clock.wait(tied) && clock.now() == 5);
    CHECK(clock.signaled(transfer) && !clock.signaled(later));
    CHECK(log.size == 3);
    CHECK(clock.advance_to(20) && !clock.advance_to(19));
    const auto instant = post(Stream::Compute, 5, 0);
    CHECK(!clock.signaled(instant));
    CHECK(clock.advance_to(20) && clock.signaled(instant));
    const auto wrapped = post(Stream::Transfer, 6, 3);
    CHECK(clock.wait(wrapped) && clock.now() == 23);
    CHECK(clock.wait(transfer) && clock.now() == 23);
    CHECK(clock.completed(Stream::Compute) == 3 && clock.completed(Stream::Transfer) == 3);
    constexpr std::array<std::uint32_t, 6> ids{2, 1, 3, 4, 5, 6};
    constexpr std::array<std::uint64_t, 6> ticks{2, 5, 5, 6, 20, 23};
    CHECK(log.ids == ids && log.ticks == ticks);
}
