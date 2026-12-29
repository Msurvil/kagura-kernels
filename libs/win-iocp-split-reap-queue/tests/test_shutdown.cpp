#include "support.hpp"

#include <future>

using namespace test;

namespace {

template<class Device>
void discard(Device device) {
    constexpr std::size_t depth = 8;
    constexpr std::size_t size = 65536;
    for (int iteration = 0; iteration < 32; ++iteration) {
        std::vector<std::byte> buffers(2 * depth * size);
        SplitReapIoEngine io(device, {depth, depth});
        for (std::size_t i = 0; i < 2 * depth; ++i) {
            const auto lane = i % 2 == 0 ? Lane::Foreground : Lane::Background;
            const auto offset = i % 3 == 0 ? size * 2 : 0;
            CHECK(io.submit(lane, offset, std::span{buffers}.subspan(i * size, size)));
        }
        // Leave all slots outstanding. Both the pending and ready lists can
        // contain work when the engine goes out of scope before the buffers.
    }
}

} // namespace

int main() {
    const auto data = pattern(65536);
    TestFile file(data);
    discard(SimulatedDevice{data});
    discard(file.path);

    ReadGate gate;
    std::array<std::byte, 256> out{};
    auto io = std::make_unique<SplitReapIoEngine>(gate.device(data));
    CHECK(io->submit(Lane::Background, 0, out));
    CHECK(gate.entered.try_acquire_for(2s));
    auto shutdown = std::async(std::launch::async, [&] { io.reset(); });
    CHECK(shutdown.wait_for(20ms) == std::future_status::timeout);
    gate.proceed.release();
    CHECK(shutdown.wait_for(2s) == std::future_status::ready);
    shutdown.get();
    CHECK(std::equal(out.begin(), out.end(), data.begin()));
}
