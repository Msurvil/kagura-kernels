#include "support.hpp"

#include <atomic>
#include <future>
#include <thread>

using namespace test;

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t block = 4 * 1024 * 1024;
constexpr std::size_t depth = 4;
using Pending = std::array<Submission, depth>;

std::chrono::nanoseconds foreground_p99(SplitReapIoEngine& io, std::span<const std::byte> data) {
    std::array<std::chrono::nanoseconds, 1024> times{};
    std::array<std::byte, 4096> buffer{};
    std::size_t offset = 0;
    for (auto& elapsed : times) {
        const auto start = Clock::now();
        auto s = io.submit(Lane::Foreground, offset, buffer);
        CHECK(s);
        auto result = io.reap_foreground(500ms);
        elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        CHECK(result && result->token == s.token && !result->error && result->bytes == buffer.size());
        CHECK(std::equal(buffer.begin(), buffer.end(), data.subspan(offset).begin()));
        offset += buffer.size();
    }
    std::sort(times.begin(), times.end());
    return times[(times.size() * 99 + 99) / 100 - 1];
}

void compare(const char* mode, std::chrono::nanoseconds idle, std::chrono::nanoseconds loaded) {
    const auto us = [](auto t) { return std::chrono::duration<double, std::micro>(t).count(); };
    std::printf("%s foreground p99 idle %.1f us, saturated %.1f us\n", mode, us(idle), us(loaded));
    // Allow for scheduler noise on shared CI hosts. The gated case also
    // requires all completions before a single background read can return.
    CHECK(loaded < idle * 4 + 1ms);
}

Pending saturate(SplitReapIoEngine& io, std::span<std::byte> buffers) {
    Pending pending{};
    for (std::size_t i = 0; i < depth; ++i) {
        pending[i] = io.submit(Lane::Background, block * i, buffers.subspan(block * i, block));
        CHECK(pending[i]);
    }
    std::array<std::byte, 1> extra{};
    CHECK(io.submit(Lane::Background, 0, extra).status == SubmitStatus::QueueFull);
    return pending;
}

void stalled(std::span<const std::byte> data, std::span<std::byte> buffers) {
    ReadGate gate;
    SplitReapIoEngine io(gate.device(data), {1, depth});
    const auto idle = foreground_p99(io, data);
    auto pending = saturate(io, buffers);
    CHECK(gate.entered.try_acquire_for(2s));
    std::promise<void> starting;
    auto reaper = std::async(std::launch::async, [&] {
        starting.set_value();
        return io.reap_background(5s);
    });
    starting.get_future().wait();
    CHECK(reaper.wait_for(20ms) == std::future_status::timeout);

    const auto loaded = foreground_p99(io, data);
    CHECK(reaper.wait_for(0ms) == std::future_status::timeout);
    gate.proceed.release();
    const auto first = reaper.get();
    CHECK(first && first->token == pending[0].token && first->bytes == block && !first->error);
    for (std::size_t i = 1; i < depth; ++i) {
        expect(io, pending[i], block);
    }
    CHECK(std::equal(data.begin(), data.end(), buffers.begin()));
    compare("blocked simulator", idle, loaded);
}

void streaming(const char* name, SplitReapIoEngine& io, std::span<const std::byte> data,
               std::span<std::byte> buffers) {
    const auto idle = foreground_p99(io, data);
    auto pending = saturate(io, buffers);
    std::atomic<bool> stop{false};
    std::atomic<std::size_t> copies{0};
    std::binary_semaphore started{0};
    std::thread background([&] {
        std::size_t count = depth;
        while (count) {
            const auto result = receive(io, Lane::Background);
            CHECK(result.bytes == block && !result.error);
            const auto it = std::find_if(pending.begin(), pending.end(), [&](Submission s) {
                return s.token == result.token;
            });
            CHECK(it != pending.end());
            const auto index = static_cast<std::size_t>(it - pending.begin());
            if (stop.load()) {
                *it = {};
                --count;
            } else {
                *it = io.submit(Lane::Background, index * block, buffers.subspan(index * block, block));
                CHECK(*it);
                if (++copies == 1) {
                    started.release();
                }
            }
        }
    });
    CHECK(started.try_acquire_for(5s));
    const auto loaded = foreground_p99(io, data);
    const auto during_run = copies.load();
    stop = true;
    background.join();
    CHECK(during_run > 1);
    CHECK(std::equal(data.begin(), data.end(), buffers.begin()));
    compare(name, idle, loaded);
}

} // namespace

int main() {
    const auto data = pattern(depth * block);
    std::vector<std::byte> buffers(data.size());
    TestFile file(data);
    stalled(data, buffers);
    SplitReapIoEngine simulated(SimulatedDevice{data}, {1, depth});
    streaming("streaming simulator", simulated, data, buffers);
    SplitReapIoEngine native(file.path, {1, depth});
    streaming("streaming file", native, data, buffers);
}
