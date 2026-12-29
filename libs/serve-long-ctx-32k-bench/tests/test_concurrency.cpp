#include "check.hpp"
#include "longctx/arena.hpp"

#include <array>
#include <barrier>
#include <thread>

using namespace longctx;

int main() {
    constexpr std::size_t clients = 4;
    ElasticKvArena arena(3, 11);
    std::barrier sync_point(clients);
    std::vector<std::jthread> workers;
    for (std::size_t id = 0; id < clients; ++id) {
        workers.emplace_back([&, id] {
            arena.create(id);
            const std::array<float, 3> marker{float(id + 1), float(id + 20), float(id + 40)};
            for (std::size_t n : {1024, 32768, 131072, 129, 45001, 257}) {
                arena.resize(id, n);
                arena.write(id, n - 1, marker, marker);
                sync_point.arrive_and_wait();
                if (id == 0) {
                    CHECK(arena.stats().live_tokens == n * clients);
                    arena.compact();
                }
                {
                    auto view = arena.read(id);
                    const auto p = view.page(view.pages() - 1);
                    CHECK(p.values.back() == marker.back());
                    CHECK(p.keys[p.keys.size() - 3] == marker.front());
                }
                sync_point.arrive_and_wait();
            }
            arena.set_idle(id, id % 2 == 0);
        });
    }
    workers.clear(); // join every request
    CHECK(arena.evict_idle() == 2);
    for (auto id : {1, 3}) {
        auto view = arena.read(id);
        CHECK(view.size() == 257);
        CHECK(view.page(4).keys.front() == float(id + 1));
    }
    arena.drain();
    const auto s = arena.stats();
    CHECK(s.reserved_bytes == 0 && s.allocated_bytes == s.reclaimed_bytes);
}
