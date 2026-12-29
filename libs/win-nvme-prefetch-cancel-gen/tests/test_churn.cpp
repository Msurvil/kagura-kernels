#include "check.hpp"

#include <atomic>
#include <thread>

using namespace test;

int main() {
    constexpr std::uint32_t capacity = 63;
    constexpr auto source = pattern<512>();
    Mock mock({capacity, 32}, source);
    auto& io = mock.io;
    std::array<Ticket, capacity> old{}, tickets{};
    for (std::uint32_t i = 0; i < capacity; ++i)
        CHECK(io.submit({i, 0, 0, 32}, &old[i]) == Submit::accepted);
    mock.dispatch();

    std::atomic<bool> go{};
    auto advance = [&](std::uint64_t base) {
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        for (std::uint64_t i = base; i <= 300000; i += 3) {
            io.advance_generation(i);
            CHECK(io.generation() >= i);
        }
    };
    std::thread a(advance, 1), b(advance, 2);
    go.store(true, std::memory_order_release);
    advance(3);
    a.join();
    b.join();
    CHECK(io.generation() == 300000);
    mock.dispatch();
    CHECK(io.statistics().quarantined == capacity);
    CHECK(io.submit({1, 300000, 0, 32}) == Submit::full);
    for (auto ticket : old) CHECK(mock.post(ticket));
    CHECK(mock.drain() == capacity);

    for (std::uint64_t gen = 300000; gen < 305000; ++gen) {
        for (std::uint32_t i = 0; i < capacity; ++i) {
            CHECK(io.submit({i, gen, i, 32}, &tickets[i]) == Submit::accepted);
        }
        mock.dispatch();
        for (auto ticket : old) CHECK(!mock.post(ticket));
        CHECK(io.advance_generation(gen + 1));
        mock.dispatch();
        for (std::uint32_t i = 0; i < capacity; ++i) {
            const auto t = tickets[(i * 31) % capacity];
            CHECK(mock.post(t, i % 3 ? Mock::Outcome::automatic : Mock::Outcome::success));
            CHECK(!mock.post(t));
            if ((i & 7) == 0) mock.drain(4);
        }
        mock.drain();
        auto s = io.statistics();
        CHECK(s.available == capacity);
        balanced(s, capacity);
        old = tickets;
    }
    const auto s = io.statistics();
    CHECK(s.canceled_in_flight == 5000 * 42 + capacity);
    CHECK(s.late_completions_discarded == 5000 * 21);
    CHECK(s.wasted_bytes_saved == s.canceled_in_flight * 32);
}
