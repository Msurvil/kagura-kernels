#include "support.hpp"

#include <future>

using namespace test;

static void check_timeout(SplitReapIoEngine& io) {
    using Clock = std::chrono::steady_clock;
    CHECK(!io.reap_foreground() && !io.reap_background(-1ms));
    const auto start = Clock::now();
    CHECK(!io.reap_foreground(25ms));
    CHECK(Clock::now() - start >= 15ms);
    CHECK(!io.reap_background());
}

int main() {
    const auto data = pattern(128);
    TestFile file(data);
    std::array<std::byte, 16> out{};
    ReadGate gate;
    SplitReapIoEngine io(gate.device(data));
    SplitReapIoEngine native(file.path);
    check_timeout(io);
    check_timeout(native);

    const auto read = io.submit(Lane::Background, 10, out);
    CHECK(read && gate.entered.try_acquire_for(2s));
    CHECK(!io.reap_background());
    CHECK(!io.reap_background(10ms));
    auto waiter = std::async(std::launch::async, [&] {
        return io.reap_background(std::chrono::milliseconds::max());
    });
    CHECK(waiter.wait_for(10ms) == std::future_status::timeout);
    gate.proceed.release();
    CHECK(waiter.wait_for(2s) == std::future_status::ready);
    const auto result = waiter.get();
    CHECK(result && result->token == read.token && !result->error && result->bytes == out.size());
    CHECK(std::equal(out.begin(), out.end(), data.begin() + 10));
    CHECK(!io.reap_background());

    // Leave a native wait outstanding. A shared reaper lock would prevent
    // the other lane from returning a packet until that wait timed out.
    std::promise<void> starting;
    auto native_waiter = std::async(std::launch::async, [&] {
        starting.set_value();
        return native.reap_background(3s);
    });
    starting.get_future().wait();
    CHECK(native_waiter.wait_for(10ms) == std::future_status::timeout);
    expect(native, native.submit(Lane::Foreground, 0, out), out.size());
    CHECK(native_waiter.wait_for(0ms) == std::future_status::timeout);
    const auto real = native.submit(Lane::Background, 32, out);
    CHECK(real);
    auto packet = native_waiter.get();
    CHECK(packet && packet->token == real.token && !packet->error && packet->bytes == out.size());
    CHECK(std::equal(out.begin(), out.end(), data.begin() + 32));
}
