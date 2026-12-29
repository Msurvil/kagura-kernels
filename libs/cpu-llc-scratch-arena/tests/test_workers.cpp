#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <stdexcept>
#include <thread>

int main() {
    using namespace llc_scratch;
    constexpr std::size_t count = 8;
    PerCoreScratchPool pool(count, 4096);
    CHECK(WorkerBinding::current() == nullptr);
    {
        WorkerBinding owner(pool.worker(0));
        CHECK(test::throws<std::logic_error>([&] { WorkerBinding other(pool.worker(1)); }));
        std::jthread contender([&] {
            CHECK(test::throws<std::logic_error>([&] { WorkerBinding other(pool.worker(0)); }));
            CHECK(!WorkerBinding::current());
        });
        CHECK(WorkerBinding::current() == &pool.worker(0));
    }

    std::barrier phase(count);
    std::array<std::jthread, count> threads;
    for (std::size_t w = 0; w < count; ++w) {
        threads[w] = std::jthread([&, w] {
            CHECK(!WorkerBinding::current());
            {
                WorkerBinding binding(pool.worker(w));
                auto& arena = *WorkerBinding::current();
                CHECK(&arena == &pool.worker(w));
                for (unsigned round = 0; round < 256; ++round) {
                    const auto marker = static_cast<unsigned>(w * 256 + round);
                    auto words = arena.alloc<unsigned>(1024);
                    CHECK(words);
                    std::fill_n(words.data, 1024, marker);
                    phase.arrive_and_wait();
                    for (int i = 0; i < 1024; ++i) {
                        CHECK(words.data[i] == marker);
                    }
                    CHECK(arena.reset_round() == ScratchError::none);
                    phase.arrive_and_wait();
                }
            }
            CHECK(!WorkerBinding::current());
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (std::size_t w = 0; w < count; ++w) {
        CHECK(pool.worker(w).used() == 0);
        CHECK(pool.worker(w).check_integrity() == ScratchError::none);
    }
}
