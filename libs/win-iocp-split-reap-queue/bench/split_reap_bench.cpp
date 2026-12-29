#include "worker.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <semaphore>
#include <thread>
#include <vector>

namespace {

using namespace split_reap;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr std::size_t foreground_size = 4096;
constexpr std::size_t background_size = 2 * 1024 * 1024;
constexpr std::size_t depth = 4;
constexpr std::size_t samples = 30000;
constexpr std::size_t device_size = depth * background_size;

void require(bool ok) {
    if (!ok) {
        std::fputs("Unexpected benchmark submission, data, or completion failure\n", stderr);
        std::abort();
    }
}

// The control uses the engine's actual simulator, pool, workers and FIFO.
// Only this control directs both workers to the same completion FIFO.
class Shared {
public:
    explicit Shared(SimulatedDevice device)
        : foreground_(Lane::Foreground, 1, ready_, {device}),
          background_(Lane::Background, depth, ready_, {device}) {}

    Submission submit(Lane lane, std::uint64_t offset, std::span<std::byte> buffer) {
        return (lane == Lane::Foreground ? foreground_ : background_).submit(offset, buffer);
    }

    std::optional<IoCompletion> reap() { return ready_.reap(10s); }

private:
    detail::WorkQueue ready_;
    detail::Worker<detail::SimulatedReader> foreground_;
    detail::Worker<detail::SimulatedReader> background_;
};

struct alignas(64) Foreground {
    std::array<std::byte, foreground_size> buffer{};
    std::vector<double> latency = std::vector<double>(samples);
    std::size_t count = 0;
    IoToken token{};
    Clock::time_point start;

    void issue(auto& io) {
        start = Clock::now();
        auto read = io.submit(Lane::Foreground, count * foreground_size % device_size, buffer);
        require(static_cast<bool>(read));
        token = read.token;
    }

    void finish(auto& io, IoCompletion result) {
        const auto elapsed = Clock::now() - start;
        require(!result.error && result.token == token && result.bytes == buffer.size());
        latency[count++] = std::chrono::duration<double, std::micro>(elapsed).count();
        if (count < samples) {
            issue(io);
        }
    }
};

std::uint64_t checksum(std::span<const std::byte> data) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < data.size(); i += 64) {
        sum += std::to_integer<unsigned>(data[i]);
    }
    return sum;
}

struct alignas(64) Background {
    explicit Background(SimulatedDevice device, bool validate) : scan(validate) {
        for (std::size_t i = 0; i < depth; ++i) {
            expected[i] = checksum(device.storage.subspan(i * background_size, background_size));
        }
    }

    bool scan;
    std::array<std::uint64_t, depth> expected{};
    std::vector<std::byte> buffers = std::vector<std::byte>(device_size);
    std::array<IoToken, depth> pending{};
    std::size_t count = 0;
    std::size_t active = 0;

    std::span<std::byte> buffer(std::size_t i) {
        return std::span{buffers}.subspan(i * background_size, background_size);
    }

    void issue(auto& io, std::size_t i) {
        auto read = io.submit(Lane::Background, i * background_size, buffer(i));
        require(static_cast<bool>(read));
        pending[i] = read.token;
        ++active;
    }

    void prime(auto& io) {
        for (std::size_t i = 0; i < depth; ++i) {
            issue(io, i);
        }
    }

    void finish(auto& io, IoCompletion result, bool refill) {
        const auto it = std::find(pending.begin(), pending.end(), result.token);
        require(!result.error && it != pending.end() && result.bytes == background_size);
        const auto i = static_cast<std::size_t>(it - pending.begin());
        if (scan) {
            require(checksum(buffer(i)) == expected[i]);
        }
        *it = {};
        --active;
        ++count;
        if (refill) {
            issue(io, i);
        }
    }
};

void report(const char* queues, Foreground& fg, const Background& bg, Clock::time_point start) {
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    const double bytes = static_cast<double>(fg.count) * foreground_size +
                         static_cast<double>(bg.count) * background_size;
    std::sort(fg.latency.begin(), fg.latency.end());
    std::printf("%-8s %-8s %10.2f %10.2f %12.1f %10zu\n", bg.scan ? "scan" : "none", queues,
                fg.latency[samples / 2 - 1], fg.latency[samples * 99 / 100 - 1],
                bytes / seconds / 1e6, bg.count);
}

void run_shared(SimulatedDevice device, bool scan) {
    Shared io(device);
    Foreground fg;
    Background bg(device, scan);
    const auto start = Clock::now();
    bg.prime(io);
    fg.issue(io);
    while (fg.count < samples || bg.active) {
        const auto packet = io.reap();
        require(packet.has_value());
        if (packet->token.lane == Lane::Foreground) {
            fg.finish(io, *packet);
        } else {
            bg.finish(io, *packet, fg.count < samples);
        }
    }
    report("shared", fg, bg, start);
}

void run_split(SimulatedDevice device, bool scan) {
    SplitReapIoEngine io(device, {1, depth});
    Foreground fg;
    Background bg(device, scan);
    std::atomic<bool> done{false};
    std::binary_semaphore ready{0};
    std::thread reaper([&] {
        ready.acquire();
        do {
            const auto packet = io.reap_background(10s);
            require(packet.has_value());
            bg.finish(io, *packet, !done.load());
        } while (bg.active);
    });
    const auto start = Clock::now();
    bg.prime(io);
    ready.release();
    fg.issue(io);
    while (fg.count < samples) {
        const auto packet = io.reap_foreground(10s);
        require(packet.has_value());
        fg.finish(io, *packet);
    }
    done = true;
    reaper.join();
    report("split", fg, bg, start);
}

} // namespace

int main() {
    std::vector<std::byte> source(device_size);
    for (std::size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<std::byte>((i / 64 + i / background_size) % 251);
    }
    std::printf("Simulated reads, foreground %zu x 4 KiB at depth 1, background 2 MiB at depth %zu\n",
                samples, depth);
    std::puts("BG work  queue     FG p50 us  FG p99 us         MB/s   BG reads");
    for (bool scan : {false, true}) {
        run_shared({source}, scan);
        run_split({source}, scan);
    }
}
