#include <rate_limiter/rate_limiter.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {
using namespace rate_limiter;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    "Line " + std::to_string(__LINE__) + " failed " #condition); } while (false)

void expect(Decision decision, Nanoseconds delay = 0,
            std::source_location location = std::source_location::current()) {
    if (decision.allowed != (delay == 0) || decision.retry_after_ns != delay) {
        throw std::runtime_error("Line " + std::to_string(location.line()) +
            " expected retry " + std::to_string(delay) + ", got " +
            std::to_string(decision.retry_after_ns) + ", allowed=" +
            std::to_string(decision.allowed));
    }
}

template<class F>
void invalid_config(F make) {
    try {
        make();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid configuration accepted");
}

void bucket_tests() {
    invalid_config([] { AtomicTokenBucket bucket({0, 1, 1}); });
    invalid_config([] { AtomicTokenBucket bucket({1, 0, 1}); });
    invalid_config([] { AtomicTokenBucket bucket({1, 1, 0}); });
    invalid_config([] { AtomicTokenBucket bucket({Decision::never, 1, 2}); });

    AtomicTokenBucket bucket({5, 3, second});
    expect(bucket.try_acquire(6, 0), Decision::never);
    expect(bucket.try_acquire(5, 0));
    expect(bucket.try_acquire(0, 0));
    expect(bucket.try_acquire(1, 0), 333'333'334);
    expect(bucket.try_acquire(1, 333'333'333), 1);
    expect(bucket.try_acquire(1, 333'333'334));
    expect(bucket.try_acquire(1, 666'666'667));
    expect(bucket.try_acquire(1, second));
    expect(bucket.try_acquire(5, second), 1'666'666'667);
    expect(bucket.try_acquire(5, minute));
    expect(bucket.try_acquire(1, minute), 333'333'334);

    AtomicTokenBucket slow({4, 1, 2 * second});
    expect(slow.try_acquire(4, 0));
    slow.refund(2, second);
    expect(slow.try_acquire(3, second), second);
    expect(slow.try_acquire(2, second));
    expect(slow.try_acquire(1, 2 * second));
    slow.refund(Decision::never, 3 * second);
    expect(slow.try_acquire(4, 3 * second));
    expect(slow.try_acquire(1, 3 * second), 2 * second);
    slow.refund(Decision::never, minute);
    expect(slow.try_acquire(4, minute));
    expect(slow.try_acquire(1, minute), 2 * second);

    AtomicTokenBucket fast({7, 11, 3});
    const auto last = fast.max_time_ns();
    expect(fast.try_acquire(7, last - 1));
    expect(fast.try_acquire(3, last));
    expect(fast.try_acquire(1, last), 1);
    expect(fast.try_acquire(1, last + 1), Decision::never);

    // Independent model in nineteenths of a token, updated on every tick.
    AtomicTokenBucket actual({37, 7, 19});
    std::uint64_t balance = 37 * 19;
    for (Nanoseconds now = 0; now < 20'000; ++now) {
        balance = std::min<std::uint64_t>(37 * 19, balance + 7);
        const auto cost = (now * 31 + now / 5) % 41;
        if (now % 17 == 0) {
            actual.refund(cost, now);
            balance = std::min<std::uint64_t>(37 * 19, balance + cost * 19);
        } else if (cost > 37) {
            expect(actual.try_acquire(cost, now), Decision::never);
        } else if (balance < cost * 19) {
            expect(actual.try_acquire(cost, now), (cost * 19 - balance + 6) / 7);
        } else {
            balance -= cost * 19;
            expect(actual.try_acquire(cost, now));
        }
    }
}

void window_tests() {
    invalid_config([] { AtomicSlidingWindowCounter window(0, second); });
    invalid_config([] { AtomicSlidingWindowCounter window(1, 0); });
    invalid_config([] { AtomicSlidingWindowCounter window(1U << 31, second); });
    AtomicSlidingWindowCounter window(10, 100);
    expect(window.try_acquire(11, 99), Decision::never);
    expect(window.try_acquire(10, 99));
    expect(window.try_acquire(1, 99), 11);
    expect(window.try_acquire(1, 100), 10);
    expect(window.try_acquire(1, 109), 1);
    expect(window.try_acquire(1, 110));
    expect(window.try_acquire(1, 99), Decision::never);
    expect(window.try_acquire(8, 190));
    expect(window.try_acquire(10, 190), 110);
    expect(window.try_acquire(10, 300));
    expect(window.try_acquire(10, 10'000));

    // The product of the count and window length exceeds uint64_t.
    AtomicSlidingWindowCounter big(2'000'000'000, minute);
    expect(big.try_acquire(2'000'000'000, 0));
    expect(big.try_acquire(1, minute), 30);
    expect(big.try_acquire(1, minute + 29), 1);
    expect(big.try_acquire(1, minute + 30));
    AtomicSlidingWindowCounter tiny(1, 1);
    expect(tiny.try_acquire(1, std::uint64_t{1} << 32), Decision::never);

    // Search future nanoseconds directly to check the closed-form retries.
    AtomicSlidingWindowCounter actual(13, 17);
    std::array<std::uint64_t, 600> counts{};
    for (Nanoseconds now = 0; now < 10'000; ++now) {
        const auto cost = (now * 7 + now / 3) % 14;
        const auto fits = [&](Nanoseconds t) {
            const auto index = t / 17;
            const auto prior = index ? counts[index - 1] : 0;
            return (counts[index] + cost) * 17 + prior * (17 - t % 17) <= 13 * 17;
        };
        Nanoseconds delay = 0;
        while (!fits(now + delay)) {
            ++delay;
        }
        expect(actual.try_acquire(cost, now), delay);
        if (!delay) {
            counts[now / 17] += cost;
        }
    }
}

void dual_tests() {
    DualRateLimiter gate(3, 10);
    expect(gate.try_acquire(8, 0));
    for (int i = 0; i < 1'000; ++i) {
        expect(gate.try_acquire(3, 0), 6 * second);
        expect(gate.try_acquire(11, 0), Decision::never);
    }
    expect(gate.try_acquire(2, 0));
    gate.refund(5, 0);
    expect(gate.try_acquire(5, 0));
    expect(gate.try_acquire(1, 0), 20 * second);
    expect(gate.try_acquire(10, 0), minute);
    gate.refund(Decision::never, 0);
    expect(gate.try_acquire(0, 0), 20 * second);
    expect(gate.try_acquire(10, 20 * second));

    DualRateLimiter custom({1, 1, 5}, {10, 1, 100});
    expect(custom.try_acquire(2, 0));
    expect(custom.try_acquire(8, 0), 5);
    expect(custom.try_acquire(8, 5));
    expect(custom.try_acquire(1, 5), 95);
    expect(custom.try_acquire(0, 10));
    expect(custom.try_acquire(1, custom.max_time_ns() + 1), Decision::never);
}

Dispatch pop(DrrFairQueue& queue, Nanoseconds now) {
    const auto result = queue.try_dequeue(now);
    CHECK(result.has_value());
    return *result;
}

void queue_tests() {
    invalid_config([] { DrrFairQueue queue({2, 1, 0}); });
    invalid_config([] { DrrFairQueue queue({2, 1, 1}, {{1, 0}}); });
    DrrFairQueue capped({3, 2, 1});
    CHECK(!capped.try_dequeue(0));
    CHECK(capped.enqueue({1, 11, 1}, 1));
    CHECK(capped.enqueue({1, 12, 1}, 2));
    CHECK(!capped.enqueue({1, 13, 1}, 3));
    CHECK(capped.enqueue({2, 21, 0}, 4));
    CHECK(!capped.enqueue({3, 31, 1}, 5));
    CHECK(capped.stats().pending == 3);
    CHECK(capped.stats().active_tenants == 2);
    CHECK(pop(capped, 8).request.request_id == 11);
    const auto interactive = pop(capped, 12);
    CHECK(interactive.request.request_id == 21);
    CHECK(interactive.wait_ns == 8);
    CHECK(pop(capped, 13).request.request_id == 12);
    const auto stats = capped.stats();
    CHECK(stats.pending == 0 && stats.active_tenants == 0);
    CHECK(stats.rejected == 2 && stats.dispatched == 3);
    CHECK(stats.total_wait_ns == 26 && stats.max_wait_ns == 11);

    // Each complete round charges 6, 12 and 18 tokens, despite different costs.
    DrrFairQueue weighted({3'000, 1'000, 6}, {{1, 2}, {2, 3}});
    constexpr std::array costs{1U, 4U, 9U};
    for (std::uint64_t i = 0; i < 1'000; ++i) {
        for (TenantId tenant = 0; tenant < 3; ++tenant) {
            CHECK(weighted.enqueue({tenant, i, costs[tenant]}, 0));
        }
    }
    std::array<std::uint64_t, 3> service{};
    for (int i = 0; i < 1'100; ++i) {
        const auto request = pop(weighted, 1).request;
        const auto tenant = request.tenant_id;
        CHECK(request.request_id == service.at(tenant) / costs.at(tenant));
        service[tenant] += request.estimated_tokens;
    }
    CHECK(service[0] == 600 && service[1] == 1'200 && service[2] == 1'800);

    DrrFairQueue mixed({20, 19, 1});
    CHECK(mixed.enqueue({1, 0, 16}, 0));
    for (std::uint64_t i = 0; i < 19; ++i) {
        CHECK(mixed.enqueue({2, i, 1}, 0));
    }
    for (int i = 0; i < 15; ++i) {
        CHECK(pop(mixed, 1).request.tenant_id == 2);
    }
    CHECK(pop(mixed, 1).request.tenant_id == 1);

    DrrFairQueue large({3, 2, 1});
    CHECK(large.enqueue({0, 1, UINT32_MAX}, 0));
    CHECK(large.enqueue({1, 2, UINT32_MAX - 1}, 0));
    CHECK(pop(large, 1).request.request_id == 2);
    CHECK(pop(large, 1).request.request_id == 1);
    CHECK(large.enqueue({0, 3, 2}, 0));
    CHECK(large.enqueue({1, 4, 1}, 0));
    CHECK(pop(large, 1).request.request_id == 4);

    // An idle tenant cannot save the four leftover credits for its return.
    DrrFairQueue returning({2, 1, 5});
    CHECK(returning.enqueue({1, 0, 1}, 0));
    CHECK(pop(returning, 1).request.request_id == 0);
    CHECK(returning.enqueue({1, 1, 9}, 1));
    CHECK(returning.enqueue({2, 2, 5}, 1));
    CHECK(pop(returning, 2).request.request_id == 2);
    CHECK(pop(returning, 3).request.request_id == 1);
}

constexpr std::size_t workers = 4;

template<class F>
void parallel(F task) {
    std::barrier start(static_cast<std::ptrdiff_t>(workers));
    std::array<std::jthread, workers> threads;
    for (std::size_t i = 0; i < workers; ++i) {
        threads[i] = std::jthread([&, i] {
            start.arrive_and_wait();
            task(i, start);
        });
    }
}

void stress_tests() {
    // A barrier at every timestamp makes the exact cumulative budget known
    // without imposing any order on the concurrent CAS operations inside it.
    constexpr std::size_t rounds = 200;
    constexpr Nanoseconds step = 1'369;
    AtomicTokenBucket bucket({997, 7, 13});
    std::array<std::array<std::uint64_t, rounds>, workers> grants{};
    parallel([&](std::size_t worker, auto& barrier) {
        for (std::size_t tick = 0; tick < rounds; ++tick) {
            barrier.arrive_and_wait();
            std::uint64_t accepted = 0;
            for (int i = 0; i < 1'000; ++i) {
                accepted += bucket.try_acquire(1, tick * step).allowed;
            }
            grants[worker][tick] = accepted;
        }
    });
    std::uint64_t cumulative = 0;
    for (std::size_t tick = 0; tick < rounds; ++tick) {
        for (const auto& worker : grants) {
            cumulative += worker[tick];
        }
        CHECK(cumulative == 997 + tick * step * 7 / 13);
    }

    // Half the workers race the window rollover. At the boundary the
    // previous count still has weight one, so both groups share one budget.
    AtomicSlidingWindowCounter window(20'000, 100);
    std::array<std::uint64_t, workers> accepted{};
    parallel([&](std::size_t worker, auto&) {
        for (int i = 0; i < 20'000; ++i) {
            accepted[worker] += window.try_acquire(1, 99 + worker % 2).allowed;
        }
    });
    std::uint64_t total = 0;
    for (auto count : accepted) {
        total += count;
    }
    CHECK(total == 20'000);

    // Exercise credit CAS retries independently of the dual gate.
    AtomicTokenBucket refundable({40'000, 1, second});
    accepted.fill(0);
    parallel([&](std::size_t worker, auto&) {
        for (int i = 0; i < 8'000; ++i) {
            if (refundable.try_acquire(2, 0).allowed) {
                ++accepted[worker];
                refundable.refund(1, 0);
            }
        }
    });
    for (auto count : accepted) {
        CHECK(count == 8'000);
    }
    expect(refundable.try_acquire(8'000, 0));
    expect(refundable.try_acquire(1, 0), second);

    // Every completed generation spends one token net. Once TPM rejects,
    // all remaining RPM must still be available for zero-token admissions.
    DualRateLimiter gate(40'000, 20'001);
    accepted.fill(0);
    parallel([&](std::size_t worker, auto&) {
        for (int i = 0; i < 20'000; ++i) {
            if (gate.try_acquire(2, 0).allowed) {
                ++accepted[worker];
                gate.refund(1, 0);
            }
        }
    });
    total = 0;
    for (auto count : accepted) {
        total += count;
    }
    while (total < 20'000 && gate.try_acquire(2, 0).allowed) {
        ++total;
        gate.refund(1, 0);
    }
    CHECK(total == 20'000);
    expect(gate.try_acquire(2, 0), (minute + 20'000) / 20'001);
    expect(gate.try_acquire(1, 0));
    for (int i = 0; i < 19'999; ++i) {
        expect(gate.try_acquire(0, 0));
    }
    expect(gate.try_acquire(0, 0), 1'500'000);
}
} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "bucket") {
            bucket_tests();
        } else if (suite == "window") {
            window_tests();
        } else if (suite == "dual") {
            dual_tests();
        } else if (suite == "queue") {
            queue_tests();
        } else if (suite == "stress") {
            stress_tests();
        } else {
            throw std::invalid_argument("Unknown test suite");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
