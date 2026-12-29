#include "file_fixture.hpp"

#include <algorithm>

using namespace test;

int main() {
    File file;
    bool rejected = false;
    try { Prefetcher unused({1, 1}, file.folder / "missing.bin"); }
    catch (const std::system_error&) { rejected = true; }
    CHECK(rejected);

    constexpr Config cfg{4, 160000, 2};
    Prefetcher native(cfg, file.path);
    Mock mock(cfg, file.data);
    std::vector<std::byte> actual(cfg.slot_bytes), expected(cfg.slot_bytes);
    for (Request r : {Request{0, 2, 33, 1}, Request{1, 2, 3, 160000},
                      Request{2, 2, file.data.size() - 1234, 90000},
                      Request{3, 2, file.data.size(), 88}, Request{4, 2, 1ull << 33, 32}}) {
        Ticket t;
        CHECK(native.submit(r) == Submit::accepted);
        CHECK(mock.io.submit(r, &t) == Submit::accepted);
        mock.dispatch();
        CHECK(mock.post(t) && mock.drain() == 1);
        Completion a, b;
        CHECK(mock.io.try_receive(expected, b) == Receive::ready);
        eventually([&] { return native.try_receive(actual, a) == Receive::ready; });
        CHECK(a.request == b.request && a.bytes == b.bytes && a.error == b.error);
        CHECK(std::equal(actual.begin(), actual.begin() + a.bytes, expected.begin()));
    }
    CHECK(native.statistics().completed_useful == 5);
    // A completed, unconsumed read must be purged even without further calls
    // to submit or receive. The dispatcher's wake alone drives reclamation.
    CHECK(native.submit({5, 2, 0, 32}) == Submit::accepted);
    eventually([&] { return native.statistics().ready == 1; });
    CHECK(native.advance_generation(3));
    eventually([&] { return native.statistics().available == cfg.capacity; });
    CHECK(native.statistics().late_completions_discarded == 1);

    for (unsigned i = 0; i < 32; ++i) {
        Prefetcher transient(cfg, file.path);
        for (std::uint32_t j = 0; j < cfg.capacity; ++j)
            CHECK(transient.submit({j, 2, 40, cfg.slot_bytes}) == Submit::accepted);
        if (i % 2) CHECK(transient.advance_generation(3));
        // Destroy with queued, issued, or completed requests still owned.
    }
}
