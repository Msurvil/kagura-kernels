#include "check.hpp"
#include "spin_park/controller.hpp"

#include <array>
#include <atomic>
#include <memory>

namespace {
std::atomic<std::size_t> calls{};
void count_call(std::size_t) { calls.fetch_add(1, std::memory_order_relaxed); }
} // namespace

int main() {
    constexpr std::size_t workers = 6;
    spin_park::AdaptiveSpinParkController pool(workers);
    std::array<std::thread::id, workers> ids{};
    pool.dispatch_and_wait(workers, [&](std::size_t i) { ids[i] = std::this_thread::get_id(); });
    for (std::size_t i = 0; i < workers; ++i) {
        CHECK(ids[i] != std::this_thread::get_id());
        CHECK(ids[i] != std::thread::id{});
        for (std::size_t j = 0; j < i; ++j) {
            CHECK(ids[i] != ids[j]);
        }
    }
    std::array<std::atomic<int>, 1025> hits{};
    const auto task = [&, token = std::make_unique<int>(7)](std::size_t index) {
        CHECK(index < hits.size());
        CHECK(ids[index % workers] == std::this_thread::get_id());
        hits[index].fetch_add(*token, std::memory_order_relaxed);
    };
    for (std::size_t n : {1, 2, 5, 6, 7, 17, 1025, 0}) {
        pool.dispatch_and_wait(n, task);
        for (std::size_t i = 0; i < hits.size(); ++i) {
            CHECK(hits[i].exchange(0) == (i < n ? 7 : 0));
        }
    }
    pool.dispatch_and_wait(19, count_call);
    CHECK(calls.load() == 19);
    pool.dispatch_and_wait(1, [ptr = std::make_unique<int>(13)](std::size_t) mutable {
        CHECK(*ptr == 13);
        ptr.reset();
    });
}
