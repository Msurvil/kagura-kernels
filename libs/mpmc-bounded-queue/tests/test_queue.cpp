// SPDX-License-Identifier: MIT
#include <mpmc/bounded_queue.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <latch>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace {

// Keep checks and the operations they exercise active in Release builds.
#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "check failed at line " << __LINE__ << ": " #expr << '\n'; \
    std::abort(); \
} } while (false)

void fifo() {
    for (std::size_t n : {0u, 1u, 3u, 6u}) {
        try {
            mpmc::bounded_queue<int> invalid(n);
            CHECK(false);
        } catch (const std::invalid_argument&) {
        }
    }

    mpmc::bounded_queue<int> q(2);
    CHECK(q.capacity() == 2 && q.empty() && !q.full());
    int out = -1;
    CHECK(!q.try_pop(out) && out == -1);
    const int first = 11;
    CHECK(q.try_push(first));
    CHECK(q.approx_size() == 1 && !q.full() && !q.empty());
    CHECK(q.emplace(12));
    CHECK(q.full() && !q.try_push(13));
    CHECK(q.try_pop(out) && out == 11);
    CHECK(q.try_push(13));
    CHECK(q.try_pop(out) && out == 12);
    CHECK(q.try_pop(out) && out == 13);
    CHECK(!q.try_pop(out) && q.empty());
}

void wraparound() {
    mpmc::bounded_queue<std::size_t> q(8);
    for (std::size_t cycle = 0; cycle < 100'000; ++cycle) {
        const auto base = cycle * q.capacity();
        for (std::size_t i = 0; i < q.capacity(); ++i) {
            CHECK(q.try_push(base + i));
            CHECK(q.approx_size() == i + 1);
        }
        CHECK(q.full() && !q.emplace(base));
        std::size_t out = 0;
        for (std::size_t i = 0; i < q.capacity(); ++i) {
            CHECK(q.try_pop(out) && out == base + i);
            CHECK(q.approx_size() == q.capacity() - i - 1);
        }
        CHECK(q.empty() && !q.try_pop(out));
    }
}

struct alignas(128) tracked {
    static inline int constructed = 0;
    static inline int destroyed = 0;
    int value;

    explicit tracked(int v) noexcept : value(v) {
        CHECK(reinterpret_cast<std::uintptr_t>(this) % alignof(tracked) == 0);
        ++constructed;
    }
    tracked(tracked&& other) noexcept : tracked(std::exchange(other.value, -1)) {}
    tracked& operator=(tracked&& other) noexcept {
        value = std::exchange(other.value, -1);
        return *this;
    }
    tracked(const tracked&) = delete;
    tracked& operator=(const tracked&) = delete;
    ~tracked() { ++destroyed; }
};

void lifetime() {
    {
        tracked source(2);
        tracked out(0);
        {
            mpmc::bounded_queue<tracked> q(4);
            CHECK(q.emplace(1));
            CHECK(q.try_push(std::move(source)) && source.value == -1);
            CHECK(q.emplace(3) && q.emplace(4));
            CHECK(!q.emplace(5));
            CHECK(tracked::constructed == 6 && tracked::destroyed == 0);
            CHECK(q.try_pop(out) && out.value == 1);
            CHECK(q.try_pop(out) && out.value == 2);
            CHECK(tracked::destroyed == 2);
            CHECK(q.emplace(5));
            CHECK(tracked::constructed - tracked::destroyed == 5);
            // Three live objects straddle the physical end of the ring.
        }
        CHECK(tracked::destroyed == 5);
    }
    CHECK(tracked::constructed == 7);
    CHECK(tracked::constructed == tracked::destroyed);
}

void batch() {
    mpmc::bounded_queue<int> q(4);
    const int input[] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::array<int, 6> output{};
    CHECK(q.try_push_batch(input, 0) == 0);
    CHECK(q.try_pop_batch(output.data(), output.size()) == 0);
    CHECK(q.try_push_batch(input, 8) == 4);
    CHECK(q.try_push_batch(input + 4, 4) == 0);
    CHECK(q.try_pop_batch(output.data(), 0) == 0 && q.full());
    CHECK(q.try_pop_batch(output.data(), 3) == 3);
    CHECK((output == std::array{1, 2, 3, 0, 0, 0}));
    CHECK(q.try_push_batch(input + 4, 4) == 3);
    CHECK(q.try_pop_batch(output.data(), output.size()) == 4);
    CHECK((output == std::array{4, 5, 6, 7, 0, 0}));
    CHECK(q.try_push_batch(input, 3) == 3);
    int first = 0;
    CHECK(q.try_pop(first) && first == 1);
    CHECK(q.try_pop_batch(output.data(), output.size()) == 2);
    CHECK((output == std::array{2, 3, 6, 7, 0, 0}));
    CHECK(q.empty());

    mpmc::bounded_queue<std::unique_ptr<int>> moves(2);
    std::array ptrs{std::make_unique<int>(10), std::make_unique<int>(11),
                    std::make_unique<int>(12)};
    CHECK(moves.try_push_batch(ptrs.data(), ptrs.size()) == 2);
    CHECK(!ptrs[0] && !ptrs[1] && *ptrs[2] == 12);
    CHECK(!moves.try_push(std::move(ptrs[2])) && *ptrs[2] == 12);
    CHECK(moves.try_pop_batch(ptrs.data(), ptrs.size()) == 2);
    CHECK(*ptrs[0] == 10 && *ptrs[1] == 11 && *ptrs[2] == 12);
}

void spin() {
    using ptr = std::unique_ptr<int>;
    mpmc::bounded_queue<ptr> q(2);
    std::atomic_bool cancel{true};
    auto item = std::make_unique<int>(1);
    ptr out;
    CHECK(!q.push_spin(std::move(item), 0));
    CHECK(!q.push_spin(std::move(item), 100, &cancel) && item);
    CHECK(q.push_spin(std::move(item), 1) && !item);
    CHECK(!q.pop_spin(out, 0));
    CHECK(!q.pop_spin(out, 100, &cancel) && !out);
    CHECK(q.try_push(std::make_unique<int>(2)));
    item = std::make_unique<int>(3);
    CHECK(!q.push_spin(std::move(item), 32) && *item == 3);
    cancel.store(false, std::memory_order_release);
    CHECK(q.pop_spin(out, 1, &cancel) && *out == 1);
    CHECK(q.pop_spin(out, 1) && *out == 2);
    CHECK(!q.pop_spin(out, 32) && *out == 2);

    constexpr auto budget = (std::numeric_limits<std::size_t>::max)();
    std::thread reader([&] {
        CHECK(q.pop_spin(out, budget, &cancel) && *out == 3);
        CHECK(!q.pop_spin(out, budget, &cancel) && *out == 3);
    });
    CHECK(q.push_spin(std::move(item), budget));
    while (!q.empty()) {
        std::this_thread::yield();
    }
    cancel.store(true, std::memory_order_release);
    reader.join();
}

struct pause_point {
    std::latch claimed{1};
    std::latch resume{1};

    void stop() noexcept {
        claimed.count_down();
        resume.wait();
    }
};

struct gated_value {
    int value;
    pause_point* reading;

    explicit gated_value(int v = 0, pause_point* writing = nullptr,
                         pause_point* on_read = nullptr) noexcept
        : value(v), reading(on_read) {
        if (writing) writing->stop();
    }

    gated_value& operator=(gated_value&& source) noexcept {
        if (source.reading) source.reading->stop();
        value = source.value;
        return *this;
    }
};

void handoff() {
    pause_point writing, reading;
    mpmc::bounded_queue<gated_value> q(2);
    gated_value out[2];

    std::thread writer([&] { CHECK(q.emplace(1, &writing, &reading)); });
    writing.claimed.wait();
    CHECK(q.emplace(2));
    // The second ticket is published, but the first is still under construction.
    CHECK(q.full() && q.try_pop_batch(out, 2) == 0);
    CHECK(!q.try_pop(out[0]));
    writing.resume.count_down();
    writer.join();

    std::thread reader([&] { CHECK(q.try_pop(out[0])); });
    reading.claimed.wait();
    CHECK(q.try_pop(out[1]) && out[1].value == 2);
    // Both tickets have been taken, but slot zero is still in use.
    CHECK(q.empty() && !q.emplace(3));
    reading.resume.count_down();
    reader.join();
    CHECK(out[0].value == 1);
    CHECK(q.emplace(3) && q.try_pop(out[0]) && out[0].value == 3);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "fifo") fifo();
    else if (name == "wraparound") wraparound();
    else if (name == "lifetime") lifetime();
    else if (name == "batch") batch();
    else if (name == "spin") spin();
    else if (name == "handoff") handoff();
    else return EXIT_FAILURE;
}
