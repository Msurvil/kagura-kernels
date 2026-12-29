#pragma once

#include "safe_io/mock_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>

namespace test_support {

[[noreturn]] inline void fail(const char* condition, const char* file, int line) noexcept {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, condition);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test_support::fail(#expr, __FILE__, __LINE__); } while (false)

inline void expect_clean(const safe_io::SafeIoSlotTable& table, std::uint64_t count) {
    const auto stats = table.statistics();
    CHECK(table.inflight() == 0);
    CHECK(stats.accepted == count);
    CHECK(stats.succeeded + stats.aborted + stats.failed == count);
    CHECK(stats.invalid_packets == 0);
    for (std::size_t i = 0; i < table.capacity(); ++i) {
        CHECK(table.inspect(i)->state == safe_io::State::Free);
    }
}

struct Event {
    std::atomic<bool> fired{false};
    void signal() noexcept {
        fired.store(true);
        fired.notify_all();
    }
    void wait() noexcept { fired.wait(false); }
};

} // namespace test_support
