#include "file_fixture.hpp"
#include "safe_io/file_backend.hpp"

#include <algorithm>
#include <thread>

namespace {

constexpr std::uint32_t count = 80;
constexpr std::size_t length = 513;

struct Results {
    std::array<std::array<std::byte, length>, count> bytes{};
    std::array<std::atomic<bool>, count> received{};
    std::atomic<unsigned> done{0};

    static void record(void* ctx, const safe_io::Completion& c) noexcept {
        auto& r = *static_cast<Results*>(ctx);
        const auto i = c.ticket.generation;
        CHECK(i < count && !r.received[i].exchange(true));
        CHECK(c.outcome == safe_io::Outcome::success);
        CHECK(c.offset == i * 769);
        CHECK(c.data.size() == length);
        std::copy(c.data.begin(), c.data.end(), r.bytes[i].begin());
        ++r.done;
        r.done.notify_one();
    }

    void wait() {
        for (auto n = done.load(); n != count; n = done.load()) {
            done.wait(n);
        }
    }
};

} // namespace

int main() {
    using namespace safe_io;
    test_support::TempFile file;
    Results actual, expected;
    SafeIoSlotTable reads(count, length, make_file_backend(file.path, 3), Results::record, &actual);
    auto owned = std::make_unique<MockBackend>();
    auto& mock = *owned;
    SafeIoSlotTable reference(count, length, std::move(owned), Results::record, &expected);
    for (std::uint32_t i = 0; i < count; ++i) {
        CHECK(reads.try_submit(i, i * 769, length) == SubmitResult::accepted);
        CHECK(reference.try_submit(i, i * 769, length) == SubmitResult::accepted);
    }
    for (auto i = count; i > 0; --i) {
        CHECK(mock.complete_one(i - 1));
    }
    actual.wait();
    reads.drain_all_before_destroy();
    test_support::expect_clean(reads, count);
    test_support::expect_clean(reference, count);
    CHECK(expected.bytes == actual.bytes);

    std::atomic<unsigned> finished{0};
    auto eof = [](void* ctx, const Completion& c) noexcept {
        CHECK(c.outcome == Outcome::success);
        CHECK(c.data.size() == (c.ticket.generation == 0 ? 3u : 0u));
        if (!c.data.empty()) {
            CHECK(c.data.front() == std::byte{253} && c.data.back() == std::byte{255});
        }
        ++*static_cast<std::atomic<unsigned>*>(ctx);
    };
    SafeIoSlotTable edges(3, 64, make_file_backend(file.path), eof, &finished);
    CHECK(edges.try_submit(0, file.length - 3, 64) == SubmitResult::accepted);
    CHECK(edges.try_submit(1, file.length, 64) == SubmitResult::accepted);
    CHECK(edges.try_submit(2, (std::uint64_t{1} << 32) + 5, 64) == SubmitResult::accepted);
    while (finished != 3) {
        std::this_thread::yield();
    }
    edges.drain_all_before_destroy();
    test_support::expect_clean(edges, 3);
}
