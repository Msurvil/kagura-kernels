#pragma once

#include <dvr/ledger.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

// Keep every check active in Release builds.
#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)

template<std::size_t Pages, std::size_t Window, std::size_t Experts>
struct Buffers {
    std::array<dvr::PageId, Pages> table{};
    std::array<dvr::PageId, Pages> free{};
    std::array<dvr::KvHandle, Window> window{};
    std::array<dvr::ExpertStats, Experts> experts{};

    dvr::Storage storage(std::span<dvr::UndoEntry> log) {
        return {table, free, window, experts, log};
    }

    void check_bytes(const Buffers& expected) const {
        static_assert(sizeof(dvr::ExpertStats) == 2 * sizeof(std::uint64_t));
        CHECK(std::memcmp(table.data(), expected.table.data(), sizeof(table)) == 0);
        CHECK(std::memcmp(free.data(), expected.free.data(), sizeof(free)) == 0);
        CHECK(std::memcmp(window.data(), expected.window.data(), sizeof(window)) == 0);
        CHECK(std::memcmp(experts.data(), expected.experts.data(), sizeof(experts)) == 0);
    }
};

inline void check_state(const dvr::SpecTransactionLedger& ledger, std::size_t page_size,
                        std::size_t capacity) {
    const auto state = ledger.state();
    const auto length = state.target.seq_len;
    CHECK(length == state.draft.seq_len);
    CHECK(state.draft.next_slot == length % state.draft.window.size());
    CHECK(state.target.pages.size() == length / page_size + (length % page_size != 0));
    CHECK(state.target.free_pages.size() + state.target.pages.size() == capacity);
    for (std::size_t i = 0; i < state.target.pages.size(); ++i) {
        CHECK(state.target.pages[i] == capacity - 1 - i);
    }
    for (std::size_t i = 0; i < state.target.free_pages.size(); ++i) {
        CHECK(state.target.free_pages[i] == i);
    }
    std::uint64_t total = 0;
    for (const auto& stats : state.cache.experts) {
        CHECK((stats.frequency == 0) == (stats.last_used == 0));
        CHECK(stats.last_used <= state.cache.touch_count);
        total += stats.frequency;
    }
    CHECK(total == state.cache.touch_count);
}

inline void check_idle(const dvr::SpecTransactionLedger& ledger) {
    CHECK(!ledger.active_round());
    CHECK(ledger.step_count() == 0);
    CHECK(ledger.log_size() == 0);
}

} // namespace test
