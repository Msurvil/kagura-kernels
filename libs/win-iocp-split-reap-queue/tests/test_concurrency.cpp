#include "support.hpp"

#include <thread>

using namespace test;

namespace {

constexpr std::size_t per_thread = 512;
constexpr std::size_t count = 2 * per_thread;

struct Results {
    std::array<Submission, count> submitted{};
    std::array<IoCompletion, count> received{};
    std::array<std::array<std::byte, 32>, count> buffers{};
};

void run(SplitReapIoEngine& io, std::span<const std::byte> data) {
    std::array<Results, 2> results{};
    std::vector<std::thread> threads;
    for (auto lane : {Lane::Foreground, Lane::Background}) {
        auto& r = results[lane == Lane::Foreground ? 0 : 1];
        for (std::size_t base : {std::size_t{0}, per_thread}) {
            threads.emplace_back([&, lane, base] {
                for (auto i = base; i < base + per_thread; ++i) {
                    r.received[i] = receive(io, lane);
                }
            });
            threads.emplace_back([&, lane, base] {
                for (auto i = base; i < base + per_thread; ++i) {
                    while (true) {
                        const auto s = io.submit(lane, i * 31, r.buffers[i]);
                        if (s) {
                            r.submitted[i] = s;
                            break;
                        }
                        CHECK(s.status == SubmitStatus::QueueFull);
                        std::this_thread::yield();
                    }
                }
            });
        }
    }
    for (auto& thread : threads) {
        thread.join();
    }

    auto order = [](const auto& a, const auto& b) { return a.token.sequence < b.token.sequence; };
    for (auto& r : results) {
        std::sort(r.submitted.begin(), r.submitted.end(), order);
        std::sort(r.received.begin(), r.received.end(), order);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& result = r.received[i];
            CHECK(!result.error && result.bytes == r.buffers[i].size());
            CHECK(result.token == r.submitted[i].token && result.token.sequence == i + 1);
            CHECK(std::equal(r.buffers[i].begin(), r.buffers[i].end(), data.subspan(i * 31).begin()));
        }
    }
    CHECK(!io.reap_background() && !io.reap_foreground());
}

} // namespace

int main() {
    const auto data = pattern(count * 32);
    TestFile file(data);
    SplitReapIoEngine simulated(SimulatedDevice{data}, {7, 3});
    SplitReapIoEngine native(file.path, {7, 3});
    run(simulated, data);
    run(native, data);
}
