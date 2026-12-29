#include "file_fixture.hpp"
#include "safe_io/file_backend.hpp"

#include <thread>

namespace {

constexpr std::uint32_t total = 100'000;
constexpr std::uint32_t groups = 8;
constexpr std::size_t bytes = 64;
static_assert(total + bytes <= test_support::TempFile::length);

struct Ledger {
    std::unique_ptr<std::atomic<bool>[]> seen = std::make_unique<std::atomic<bool>[]>(total);
    std::atomic<std::uint32_t> count{0};

    static void record(void* ctx, const safe_io::Completion& c) noexcept {
        auto& ledger = *static_cast<Ledger*>(ctx);
        const auto id = c.offset;
        CHECK(id < total && !ledger.seen[id].exchange(true));
        CHECK(c.ticket.generation == id % groups);
        if (c.outcome == safe_io::Outcome::success) {
            CHECK(c.data.size() == bytes);
            for (std::size_t i = 0; i < c.data.size(); ++i) {
                CHECK(c.data[i] == static_cast<std::byte>((id + i) & 255));
            }
        } else {
            CHECK(c.outcome == safe_io::Outcome::aborted && c.data.empty());
        }
        ++ledger.count;
    }
};

} // namespace

int main() {
    using namespace safe_io;
    test_support::TempFile file;
    Ledger ledger;
    SafeIoSlotTable table(64, bytes, make_file_backend(file.path, 4), Ledger::record, &ledger);
    std::atomic<bool> stop{false};
    std::thread cancel([&] {
        std::uint32_t generation = 0;
        while (!stop.load()) {
            table.cancel_generation(generation++ % groups);
            std::this_thread::yield();
        }
    });
    auto submit = [&](std::uint32_t start) {
        for (auto i = start; i < total; i += 2) {
            SubmitResult status;
            while ((status = table.try_submit(i % groups, i, bytes)) == SubmitResult::full) {
                std::this_thread::yield();
            }
            CHECK(status == SubmitResult::accepted);
            if (i % 5 == 0) {
                table.cancel_generation(i % groups);
            }
        }
    };
    std::thread producer(submit, 1);
    submit(0);
    producer.join();
    table.drain_all_before_destroy();
    stop.store(true);
    cancel.join();
    CHECK(ledger.count == total);
    test_support::expect_clean(table, total);
    CHECK(table.statistics().failed == 0);
}
