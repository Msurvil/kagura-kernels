#pragma once

#include "safe_io/mock_backend.hpp"

#include <array>
#include <barrier>
#include <thread>
#include <utility>

namespace race_workload {

inline constexpr std::uint32_t width = 32;
inline constexpr std::uint32_t rounds = 4096;
inline constexpr std::uint32_t operations = width * rounds;

struct Ledger {
    std::array<std::atomic<std::uint32_t>, width> seen{};
    std::atomic<std::uint64_t> violations{0};

    static void record(void* ctx, const safe_io::Completion& c) noexcept {
        auto& ledger = *static_cast<Ledger*>(ctx);
        const auto index = c.ticket.slot;
        const auto round = ledger.seen[index].fetch_add(1);
        if (c.ticket.generation != round || c.offset != round * width + index ||
            c.ticket.sequence != round + 1) {
            ++ledger.violations;
        }
        if (c.outcome == safe_io::Outcome::success) {
            if (c.data.size() != 16) {
                ++ledger.violations;
            }
            for (std::size_t i = 0; i < c.data.size(); ++i) {
                if (c.data[i] != static_cast<std::byte>((c.offset + i) & 255)) {
                    ++ledger.violations;
                }
            }
        } else if (c.outcome != safe_io::Outcome::aborted || !c.data.empty()) {
            ++ledger.violations;
        }
    }
};

inline std::uint64_t run() {
    using namespace safe_io;
    Ledger ledger;
    auto owned = std::make_unique<MockBackend>();
    auto& mock = *owned;
    SafeIoSlotTable table(width, 16, std::move(owned), Ledger::record, &ledger);
    std::barrier sync(2);
    std::thread packets([&] {
        for (std::uint32_t round = 0; round < rounds; ++round) {
            sync.arrive_and_wait();
            for (std::uint32_t i = 0; i < width; ++i) {
                const auto slot = round % 2 == 0 ? i : width - i - 1;
                const auto result = slot == 0 ? MockResult::force_abort :
                                    slot == 1 ? MockResult::force_success : MockResult::honor_cancel;
                if (!mock.complete_one(slot, result)) {
                    ++ledger.violations;
                }
            }
            sync.arrive_and_wait();
        }
    });

    for (std::uint32_t round = 0; round < rounds; ++round) {
        for (std::uint32_t i = 0; i < width; ++i) {
            if (table.try_submit(round, round * width + i, 16) != SubmitResult::accepted) {
                ++ledger.violations;
            }
        }
        sync.arrive_and_wait();
        table.cancel_generation(round);
        sync.arrive_and_wait();
        if (table.inflight() != 0 || table.cancel_generation(round) != 0) {
            ++ledger.violations;
        }
    }
    packets.join();
    table.drain_all_before_destroy();
    const auto stats = table.statistics();
    if (stats.accepted != operations || stats.succeeded + stats.aborted != operations ||
        stats.succeeded < rounds || stats.aborted < rounds || stats.invalid_packets ||
        stats.failed || table.inflight()) {
        ++ledger.violations;
    }
    for (const auto& count : ledger.seen) {
        if (count != rounds) {
            ++ledger.violations;
        }
    }
    return ledger.violations.load();
}

} // namespace race_workload
