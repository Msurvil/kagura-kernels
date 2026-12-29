#include "file_fixture.hpp"

#include <algorithm>
#include <atomic>

using namespace test;

int main() {
    File file;
    constexpr Config cfg{32, 131072};
    Prefetcher io(cfg, file.path);
    std::atomic<unsigned> producers{3};
    std::atomic<std::uint64_t> next_gen{};
    auto produce = [&](std::uint32_t layer) {
        for (unsigned i = 0; i < 6000; ++i) {
            const auto offset = (layer * 1111 + i * 73) % 300000u;
            for (;;) {
                const auto status = io.submit({layer, io.generation(), offset, cfg.slot_bytes});
                if (status == Submit::accepted) break;
                CHECK(status == Submit::full || status == Submit::stale);
                std::this_thread::yield();
            }
            if (i % 5 == 4) io.advance_generation(++next_gen);
        }
        --producers;
    };

    std::thread a(produce, 1), b(produce, 2), c(produce, 3);
    std::vector<std::byte> data(cfg.slot_bytes);
    std::uint64_t last = 0;
    Completion out;
    eventually([&] {
        if (io.try_receive(data, out) == Receive::ready) {
            CHECK(out.request.generation >= last);
            last = out.request.generation;
            CHECK(!out.error && out.bytes == cfg.slot_bytes);
            CHECK(out.request.offset <= file.data.size() - data.size());
            CHECK(std::equal(data.begin(), data.end(), file.data.data() + out.request.offset));
        }
        const bool done = !producers.load();
        const auto s = io.statistics();
        balanced(s, cfg.capacity);
        return done && s.available == cfg.capacity;
    });
    a.join();
    b.join();
    c.join();
    CHECK(io.generation() == 3600);
    CHECK(io.submit({0, 3600, 0, 55}) == Submit::accepted);
    eventually([&] { return io.try_receive(data, out) == Receive::ready; });
    CHECK(out.request.generation == 3600 && out.bytes == 55 && !out.error);
    const auto s = io.statistics();
    CHECK(s.submitted == 18001 && !s.cancel_errors && !s.failed);
    CHECK(s.available == cfg.capacity && s.completed_useful > 0);
    balanced(s, cfg.capacity);
}
