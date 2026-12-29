#include <adl/atomic_wait_park_pool.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>

namespace {
using pool = adl::atomic_wait_park_pool;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<class E, class F>
void expect_throw(F&& f) {
    try {
        f();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

void lifecycle() {
    static_assert(!std::is_copy_constructible_v<pool> && !std::is_move_constructible_v<pool>);
    expect_throw<std::invalid_argument>([] { pool empty(0); });
    if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
        expect_throw<std::invalid_argument>([] { pool huge(std::numeric_limits<std::size_t>::max()); });
    }
    pool p(1);
    CHECK(p.size() == 1);
    CHECK(p.parked_workers() == 1);
    const auto caller = std::this_thread::get_id();
    p.dispatch([&](std::size_t id) {
        CHECK(id == 0);
        CHECK(std::this_thread::get_id() != caller);
    });
    CHECK(p.parked_workers() == 1);
    p.begin_round();
    p.end_round();
    CHECK(p.parked_workers() == 1);
}

void round_errors() {
    pool p(2);
    expect_throw<std::logic_error>([&] { p.end_round(); });
    p.begin_round();
    expect_throw<std::logic_error>([&] { p.begin_round(); });
    p.dispatch([](std::size_t) {});
    p.end_round();
    expect_throw<std::logic_error>([&] { p.end_round(); });
    CHECK(p.parked_workers() == p.size());
}

void broadcast() {
    constexpr std::size_t workers = 5;
    pool p(workers);
    std::array<std::thread::id, workers> threads{};
    p.dispatch([&](std::size_t id) { threads.at(id) = std::this_thread::get_id(); });
    for (std::size_t i = 0; i < workers; ++i) {
        CHECK(threads[i] != std::thread::id{});
        for (std::size_t j = 0; j < i; ++j) {
            CHECK(threads[i] != threads[j]);
        }
    }

    std::array<int, 1003> input{};
    std::array<int, workers> partial{};
    p.begin_round();
    for (int start = -32; start <= 32; ++start) {
        std::iota(input.begin(), input.end(), start);
        p.dispatch([&](std::size_t id) {
            CHECK(threads.at(id) == std::this_thread::get_id());
            int sum = 0;
            for (std::size_t j = id; j < input.size(); j += p.size()) {
                sum += input[j];
            }
            partial[id] = sum;
        });
        CHECK(std::accumulate(partial.begin(), partial.end(), 0) ==
              std::accumulate(input.begin(), input.end(), 0));
    }
    p.end_round();
}

std::atomic<unsigned> function_calls{};
void count_call(std::size_t) { ++function_calls; }

void callables() {
    pool p(2);
    p.dispatch(count_call);
    CHECK(function_calls == 2);
    std::array<unsigned, 2> result{};
    const auto constant = [&](std::size_t i) { return ++result.at(i); };
    p.dispatch(constant);
    p.dispatch([value = std::make_unique<unsigned>(41), &result](std::size_t i) {
        result.at(i) += *value;
    });
    CHECK(result[0] == 42 && result[1] == 42);
}

void exceptions() {
    pool p(3);
    std::atomic<unsigned> finished{};
    auto fail = [&](std::size_t id) {
        if (id == 2) {
            std::this_thread::sleep_for(1ms);
            ++finished;
        } else {
            throw id;
        }
    };
    for (unsigned pass = 1; pass <= 2; ++pass) {
        if (pass == 2) {
            p.begin_round();
        }
        bool caught = false;
        try {
            p.dispatch(fail);
        } catch (std::size_t id) {
            CHECK(id == 0);
            caught = true;
        }
        CHECK(caught && finished == pass);
        if (pass == 1) {
            CHECK(p.parked_workers() == p.size());
        }
        p.dispatch([](std::size_t) {});
    }
    p.end_round();
}

void overlapping_calls() {
    pool p(2);
    p.begin_round();
    p.dispatch([&](std::size_t) {
        expect_throw<std::logic_error>([&] { p.dispatch([](std::size_t) {}); });
        expect_throw<std::logic_error>([&] { p.end_round(); });
    });
    std::atomic<bool> entered{}, release{};
    std::thread controller([&] {
        p.dispatch([&](std::size_t) {
            entered.store(true);
            entered.notify_one();
            release.wait(false);
        });
    });
    entered.wait(false);
    bool rejected = false;
    try {
        p.dispatch([](std::size_t) {});
    } catch (const std::logic_error&) {
        rejected = true;
    }
    release.store(true);
    release.notify_all();
    controller.join();
    CHECK(rejected);
    p.end_round();
}

void spin_modes() {
    pool disabled(1, {0, true});
    CHECK(disabled.mode() == adl::spin_mode::disabled);
    pool fallback(1, {1, false});
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    CHECK(fallback.mode() == adl::spin_mode::pause);
#else
    CHECK(fallback.mode() == adl::spin_mode::yield);
#endif
    for (auto* p : {&disabled, &fallback}) {
        p->begin_round();
        for (int i = 0; i < 1000; ++i) {
            p->dispatch([](std::size_t) {});
        }
        p->end_round();
        CHECK(p->parked_workers() == 1);
    }
}

void bounded_idle() {
    pool p(3, {65535, true});
    p.begin_round();
    for (int gap = 0; gap < 3; ++gap) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (p.parked_workers() != p.size()) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(1ms);
        }
        std::this_thread::sleep_for(2ms);
        CHECK(p.parked_workers() == p.size());
        p.dispatch([](std::size_t) {});
    }
    p.end_round();
    CHECK(p.parked_workers() == p.size());
}

void shutdown() {
    for (unsigned i = 0; i < 60; ++i) {
        pool p(1 + i % 4);
        if (i % 3 != 0) {
            p.begin_round();
            p.dispatch([](std::size_t) {});
            if (i % 3 == 1) {
                p.end_round();
            }
        }
    }
}

enum class pattern { parked, rounds, mixed };

template<pattern kind>
void stress() {
    constexpr std::size_t workers = 2;
    pool p(workers, {64, true});
    std::array<std::atomic<unsigned>, workers> calls{};
    std::array<unsigned, workers> observed{};
    if constexpr (kind == pattern::mixed) {
        p.begin_round();
    }
    for (unsigned cycle = 1; cycle <= 100'000; ++cycle) {
        if constexpr (kind == pattern::rounds) {
            p.begin_round();
        }
        if constexpr (kind == pattern::mixed) {
            if (cycle % 1024 == 0) {
                std::this_thread::sleep_for(50us);
            } else if (cycle % 4 == 0) {
                std::this_thread::yield();
            }
        }
        p.dispatch([&](std::size_t id) {
            CHECK(calls.at(id).fetch_add(1, std::memory_order_relaxed) == cycle - 1);
            observed.at(id) = cycle;
        });
        if constexpr (kind == pattern::rounds) {
            p.end_round();
        }
        if constexpr (kind != pattern::mixed) {
            CHECK(p.parked_workers() == workers);
        }
        for (std::size_t i = 0; i < workers; ++i) {
            CHECK(observed[i] == cycle);
            CHECK(calls[i].load(std::memory_order_relaxed) == cycle);
        }
    }
    if constexpr (kind == pattern::mixed) {
        p.end_round();
    }
}

struct test {
    std::string_view name;
    void (*run)();
};
constexpr test cases[] = {
    {"lifecycle", lifecycle}, {"round_errors", round_errors}, {"broadcast", broadcast},
    {"callables", callables}, {"exceptions", exceptions}, {"overlapping_calls", overlapping_calls},
    {"spin_modes", spin_modes}, {"bounded_idle", bounded_idle}, {"shutdown", shutdown},
    {"parked_100k", stress<pattern::parked>}, {"rounds_100k", stress<pattern::rounds>},
    {"mixed_100k", stress<pattern::mixed>}
};
} // namespace

int main(int argc, char** argv) {
    for (const auto& t : cases) {
        if (argc == 2 && t.name == argv[1]) {
            try {
                t.run();
                return 0;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s failed: %s\n", argv[1], e.what());
            } catch (...) {
                std::fprintf(stderr, "%s failed with an unexpected exception\n", argv[1]);
            }
            return 1;
        }
    }
    std::fputs("Specify a test name (see ctest -N)\n", stderr);
    return 2;
}
