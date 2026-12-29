// SPDX-License-Identifier: MIT
#include <dual_lane/scheduler.hpp>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace dual_lane;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr auto fg = Lane::Foreground;
constexpr auto bg = Lane::Background;
constexpr std::size_t KiB = 1024;
constexpr std::size_t MiB = 1024 * KiB;
constexpr auto stalled = std::chrono::microseconds::max();

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

template<class Predicate>
void eventually(Predicate predicate) {
    const auto deadline = Clock::now() + 5s;
    while (!predicate()) {
        CHECK(Clock::now() < deadline);
        std::this_thread::sleep_for(1ms);
    }
}

template<class Action>
void invalid(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void check_empty(const Scheduler& io) {
    for (auto lane : {fg, bg}) {
        // Another IOCP worker can finish the operation while its submitter
        // still owns a temporary reference.
        eventually([&] { return io.stats(lane).live_requests == 0; });
        const auto stats = io.stats(lane);
        CHECK(stats.queued_requests == 0);
        CHECK(stats.inflight_requests == 0);
        CHECK(stats.inflight_bytes == 0);
        CHECK(stats.live_requests == 0);
        CHECK(stats.live_buffers == 0);
    }
}

void check_cancelled(const IoResult& result) {
    CHECK(result.error == std::errc::operation_canceled);
    CHECK(!result.buffer);
    CHECK(result.bytes == 0);
}

void check_simulated(const IoResult& result, std::uint64_t offset, std::size_t size) {
    CHECK(!result.error);
    CHECK(result.bytes == size);
    const auto bytes = result.data();
    for (std::size_t i = 0; i < size; ++i) {
        CHECK(bytes[i] == static_cast<std::byte>((offset + i) & 255));
    }
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 100; ++attempt) {
            path = base / ("dual-lane-test-" + std::to_string(Clock::now().time_since_epoch().count()));
            if (fs::create_directory(path)) {
                return;
            }
        }
        throw std::runtime_error("cannot create test directory");
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void file_reads() {
    TempDirectory directory;
    const auto path = directory.path / "blocks.bin";
    std::vector<std::byte> reference(4 * MiB + 77);
    std::uint32_t seed = 49123;
    for (auto& value : reference) {
        seed = seed * 1664525u + 1013904223u;
        value = static_cast<std::byte>(seed >> 24);
    }
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(reference.data()),
                   static_cast<std::streamsize>(reference.size()));
        file.close();
        CHECK(file.good());
    }

    Scheduler io(path, Options{3, 3, MiB, 3});
    std::barrier start(2);
    auto reader = [&](Lane lane) {
        std::vector<IoToken> tokens;
        start.arrive_and_wait();
        for (std::size_t i = 0; i < 64; ++i) {
            tokens.push_back(io.read(lane, i * 61789, 64 * KiB + i));
        }
        for (std::size_t i = tokens.size(); i-- > 0;) {
            const auto result = tokens[i].wait_one();
            CHECK(!result.error);
            CHECK(result.bytes == 64 * KiB + i);
            CHECK(std::equal(result.data().begin(), result.data().end(), &reference[i * 61789]));
            CHECK(tokens[i].try_poll()->buffer == result.buffer);
            CHECK(!tokens[i].cancel());
        }
    };
    auto background = std::async(std::launch::async, reader, bg);
    reader(fg);
    background.get();

    for (auto lane : {fg, bg}) {
        const auto tail = io.read(lane, reference.size() - 17, KiB).wait_one();
        CHECK(!tail.error && tail.bytes == 17);
        CHECK(std::equal(tail.data().begin(), tail.data().end(), reference.end() - 17));
        const auto eof = io.read(lane, reference.size() + 100, KiB).wait_one();
        CHECK(!eof.error && eof.bytes == 0 && !eof.buffer);
        const auto high = io.read(lane, (std::uint64_t{1} << 32) + 3, KiB).wait_one();
        CHECK(!high.error && high.bytes == 0 && !high.buffer);
    }
    // Race native submission and completion with cancellation. A read may have
    // already completed when the caller asks to cancel it.
    {
        std::vector<IoToken> requests;
        for (int i = 0; i < 64; ++i) {
            requests.push_back(io.read(bg, 333, MiB, 1));
        }
        const auto cancelled = io.cancel_background_before(2);
        std::size_t observed = 0;
        for (const auto& token : requests) {
            const auto result = token.wait_one();
            if (result.error) {
                check_cancelled(result);
                ++observed;
            } else {
                CHECK(result.bytes == MiB);
                CHECK(std::equal(result.data().begin(), result.data().end(), reference.begin() + 333));
            }
        }
        CHECK(observed == cancelled);
    }
    check_empty(io);
}

void hol() {
    // The background waiter never gets a natural completion. Any dependency
    // on its lock, pool or completion stream prevents foreground progress.
    std::future<IoResult> waiter;
    Scheduler io(SimulatedDevice{100us, stalled, 500us}, Options{2, 2, 56 * MiB, 2});
    {
        std::vector<IoToken> burst;
        for (int i = 0; i < 5; ++i) {
            burst.push_back(io.read(bg, 0, 28 * MiB, 10));
        }
        eventually([&] { return io.stats(bg).live_buffers == 2; });
        std::promise<void> started;
        waiter = std::async(std::launch::async, [token = burst.front(), &started] {
            started.set_value();
            return token.wait_one();
        });
        started.get_future().get();

        const auto begin = Clock::now();
        for (const std::size_t size : {64 * KiB, 128 * KiB, 256 * KiB, 512 * KiB}) {
            const auto token = io.read(fg, 137, size);
            check_simulated(token.wait_one(), 137, size);
            CHECK(token.try_poll().has_value());
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - begin);
        std::cout << "Four foreground reads verified in " << elapsed.count()
                  << " ms while 56 MiB remained in flight\n";
        CHECK(elapsed < 5s);
        CHECK(waiter.wait_for(0s) == std::future_status::timeout);
        CHECK(io.stats(bg).inflight_bytes == 56 * MiB);
        CHECK(io.stats(bg).queued_requests == 3);
        for (const auto& token : burst) {
            CHECK(!token.try_poll());
        }
        CHECK(io.cancel_background_before(11) == burst.size());
        check_cancelled(waiter.get());
        for (const auto& token : burst) {
            check_cancelled(token.wait_one());
        }
    }
    check_empty(io);
}

void cancellation() {
    Scheduler io(SimulatedDevice{stalled, stalled}, Options{1, 2, 2 * MiB, 2});
    {
        auto old_a = io.read(bg, 0, MiB, 1);
        auto old_b = io.read(bg, 0, MiB, 2);
        auto old_queued = io.read(bg, 0, MiB, 3);
        auto fresh = io.read(bg, 0, MiB, 4);
        eventually([&] { return io.stats(bg).live_buffers == 2; });
        auto demand = io.read(fg, 0, 64 * KiB, 1);
        CHECK(io.cancel_background_before(4) == 3);
        CHECK(io.cancel_background_before(4) == 0);
        CHECK(io.cancel_background_before(2) == 0);
        CHECK(!fresh.try_poll() && !demand.try_poll());
        check_cancelled(old_a.wait_one());
        check_cancelled(old_b.wait_one());
        check_cancelled(old_queued.wait_one());
        auto late = io.read(bg, 0, MiB, 3);
        CHECK(late.try_poll().has_value());
        check_cancelled(late.wait_one());
        CHECK(!late.cancel());
        CHECK(!old_a.cancel());
        eventually([&] { return io.stats(bg).live_buffers == 1; });
        CHECK(fresh.cancel());
        CHECK(!fresh.cancel());
        check_cancelled(fresh.wait_one());
        CHECK(demand.cancel());
        check_cancelled(demand.wait_one());
        CHECK(io.stats(bg).live_buffers == 0);
    }
    {
        // Token cancellation and watermark advancement have a single winner.
        const auto token = io.read(bg, 0, KiB, 4);
        eventually([&] { return io.stats(bg).live_buffers == 1; });
        std::barrier start(5);
        std::vector<std::future<bool>> tasks;
        for (int i = 0; i < 4; ++i) {
            tasks.push_back(std::async(std::launch::async, [&, token] {
                start.arrive_and_wait();
                const bool won = token.cancel();
                check_cancelled(token.wait_one());
                return won;
            }));
        }
        start.arrive_and_wait();
        auto wins = io.cancel_background_before(5);
        for (auto& task : tasks) {
            wins += task.get() ? 1u : 0u;
        }
        CHECK(wins == 1);
    }
    check_empty(io);
}

void throttle() {
    Scheduler io(SimulatedDevice{stalled, stalled}, Options{1, 6, 16 * KiB, 4});
    {
        auto demand = io.read(fg, 0, KiB);
        auto first = io.read(bg, 0, 6 * KiB);
        auto second = io.read(bg, 0, 3 * KiB);
        eventually([&] { return io.stats(bg).live_buffers >= 1; });
        CHECK(io.stats(bg).inflight_bytes == 6 * KiB);
        CHECK(io.stats(bg).queued_requests == 1);
        CHECK(first.cancel());
        check_cancelled(first.wait_one());
        std::vector<IoToken> more;
        for (int i = 0; i < 6; ++i) {
            more.push_back(io.read(bg, 0, KiB));
        }
        eventually([&] { return io.stats(bg).live_buffers == 2; });
        CHECK(io.stats(bg).inflight_bytes == 4 * KiB);
        CHECK(io.stats(bg).peak_inflight_requests == 2);
        CHECK(io.stats(bg).peak_inflight_bytes == 6 * KiB);
        CHECK(demand.cancel());
        check_cancelled(demand.wait_one());
        eventually([&] { return io.stats(bg).live_buffers == 4; });
        CHECK(io.stats(bg).inflight_requests == 4);
        CHECK(io.stats(bg).queued_requests == 3);
        CHECK(io.cancel_background_before(1) == 7);
        check_cancelled(second.wait_one());
        for (const auto& token : more) {
            check_cancelled(token.wait_one());
        }
    }
    {
        // The head fits only after the last demand (including queued demand)
        // has completed. There is no active background job to wake the pool.
        auto a = io.read(fg, 0, KiB);
        auto b = io.read(fg, 0, KiB);
        auto full = io.read(bg, 0, 16 * KiB, 1);
        CHECK(b.cancel());
        CHECK(io.stats(bg).queued_requests == 1);
        CHECK(a.cancel());
        check_cancelled(a.wait_one());
        eventually([&] { return io.stats(bg).inflight_bytes == 16 * KiB; });
        auto extra = io.read(bg, 0, KiB, 1);
        CHECK(io.stats(bg).queued_requests == 1);
        CHECK(full.cancel());
        eventually([&] { return io.stats(bg).inflight_bytes == KiB; });
        CHECK(extra.cancel());
        check_cancelled(extra.wait_one());
        CHECK(io.stats(bg).peak_inflight_bytes == 16 * KiB);
        CHECK(io.stats(bg).peak_inflight_requests == 4);
    }
    check_empty(io);
}

void stress() {
    Scheduler io(SimulatedDevice{10us, 50us}, Options{3, 4, 48 * KiB, 3});
    constexpr int producers = 8;
    std::barrier start(producers);
    std::atomic<unsigned> verified{};
    std::atomic<unsigned> cancelled{};
    std::vector<std::future<void>> tasks;
    for (int id = 0; id < producers; ++id) {
        tasks.push_back(std::async(std::launch::async, [&, id] {
            start.arrive_and_wait();
            for (std::size_t round = 0; round < 40; ++round) {
                std::vector<IoToken> batch;
                const auto offset = 117 * round + static_cast<std::size_t>(id);
                for (std::size_t i = 0; i < 8; ++i) {
                    const auto lane = i % 3 == 0 ? fg : bg;
                    batch.push_back(io.read(lane, offset + i, KiB + i * 2000, round));
                    if (i == 1) {
                        batch.back().cancel();
                    }
                }
                if (id == 0) {
                    io.cancel_background_before(round + 1);
                }
                for (std::size_t i = batch.size(); i-- > 0;) {
                    const auto result = batch[i].wait_one();
                    if (result.error) {
                        CHECK(i % 3 != 0);
                        check_cancelled(result);
                        ++cancelled;
                    } else {
                        check_simulated(result, offset + i, KiB + i * 2000);
                        ++verified;
                    }
                    CHECK(batch[i].try_poll()->error == result.error);
                }
            }
        }));
    }
    for (auto& task : tasks) {
        task.get();
    }
    CHECK(verified >= producers * 40 * 3);
    CHECK(cancelled + verified == producers * 40 * 8);
    CHECK(io.stats(bg).peak_inflight_requests <= 3);
    CHECK(io.stats(bg).peak_inflight_bytes <= 48 * KiB);
    check_empty(io);
}

void lifecycle() {
    invalid([] { Scheduler io(SimulatedDevice{}, Options{0, 1}); });
    invalid([] { Scheduler io(SimulatedDevice{}, Options{1, 1, 0}); });
    invalid([] { Scheduler io(SimulatedDevice{-1us}); });
    try {
        TempDirectory directory;
        Scheduler missing(directory.path / "missing");
        CHECK(false);
    } catch (const std::system_error&) {
    }

    Scheduler io(SimulatedDevice{1ms, 1ms}, Options{2, 2, 2 * MiB, 2});
    invalid([&] { (void)io.read(bg, 0, 2 * MiB + 1); });
    invalid([&] { (void)io.read(fg, 0, 0); });
    invalid([&] { (void)io.read(fg, std::numeric_limits<std::uint64_t>::max(), 2); });
    {
        const auto token = io.read(bg, 17, 8192);
        auto waiter = std::async(std::launch::async, [token] { return token.wait_one(); });
        const auto result = token.wait_one();
        CHECK(result.buffer == waiter.get().buffer);
        CHECK(!token.cancel());
        check_simulated(result, 17, 8192);
    }
    {
        const auto result = io.read(fg, 999, 11).wait_one();
        CHECK(io.stats(fg).live_requests == 0);
        CHECK(io.stats(fg).live_buffers == 1);
        check_simulated(result, 999, 11);
    }
    (void)io.read(bg, 5, 256);
    eventually([&] { return io.stats(bg).live_requests == 0; });
    check_empty(io);

    std::vector<IoToken> surviving;
    {
        Scheduler closing(SimulatedDevice{stalled, stalled}, Options{1, 1});
        for (int i = 0; i < 12; ++i) {
            surviving.push_back(closing.read(i % 2 ? fg : bg, 0, KiB));
        }
        eventually([&] {
            return closing.stats(fg).live_buffers == 1 && closing.stats(bg).live_buffers == 1;
        });
    }
    for (const auto& token : surviving) {
        check_cancelled(token.wait_one());
        CHECK(!token.cancel());
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view test = argv[1];
        if (test == "file_reads") file_reads();
        else if (test == "hol") hol();
        else if (test == "cancellation") cancellation();
        else if (test == "throttle") throttle();
        else if (test == "stress") stress();
        else if (test == "lifecycle") lifecycle();
        else throw std::runtime_error("unknown test");
        std::cout << test << " passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
