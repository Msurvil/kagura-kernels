// SPDX-License-Identifier: MIT
#include "subblock/file_engine.hpp"
#include "subblock/simulator.hpp"
#include "allocation_counter.hpp"
#include "support.hpp"

#include <new>

int main() {
    using namespace subblock;
    using namespace test;
    auto data = pattern(9 * mib + 3);
    const TestFile fixture{"subblock-allocation-test.bin", data};
    FileEngine file{fixture.path};
    SimulatedEngine sim;
    StreamPipeline pipeline;
    Request request{1, 3, std::span{data}.first(9 * mib)};
    std::stop_source stop;
    std::size_t callbacks = 0;

    // Verify that the executable really linked both replacement allocators.
    allocation_counter::start();
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](sector_bytes, std::align_val_t{sector_bytes}),
                        std::align_val_t{sector_bytes});
    CHECK(allocation_counter::stop() == 2);

    allocation_counter::start();
    for (const auto order : {Order::eager, Order::in_order}) {
        for (unsigned seed = 1; seed <= 3; ++seed) {
            sim.reset(seed);
            CHECK(pipeline.run(sim, {&request, 1}, [&](ChunkEvent event) noexcept {
                sim.transfer(event.byte_len);
                ++callbacks;
            }, order));
            CHECK(pipeline.run(file, {&request, 1}, [&](ChunkEvent) noexcept {
                ++callbacks;
            }, order));
        }
    }
    request.cancellation = stop.get_token();
    CHECK(!pipeline.run(file, {&request, 1}, [&](ChunkEvent) noexcept { stop.request_stop(); }));
    CHECK(request.result.status == Status::cancelled);
    request.cancellation = {};
    request.file_offset = data.size();
    CHECK(!pipeline.run(file, {&request, 1}, [](ChunkEvent) noexcept { CHECK(false); }));
    CHECK(request.result.status == Status::short_read);
    const auto count = allocation_counter::stop();

    CHECK(callbacks == 12 * 18);
    std::printf("Hot-path C++ allocations: %zu\n", count);
    CHECK(count == 0);
}
