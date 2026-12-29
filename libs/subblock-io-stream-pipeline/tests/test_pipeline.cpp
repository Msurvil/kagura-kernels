// SPDX-License-Identifier: MIT
#include "subblock/file_engine.hpp"
#include "subblock/simulator.hpp"
#include "support.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace subblock;
using namespace test;

struct ScriptedEngine final : ReadEngine {
    explicit ScriptedEngine(std::span<const std::byte> input, std::size_t depth = 16)
        : ReadEngine(depth), source(input) {
        CHECK(depth <= queued.size());
    }

    struct Entry {
        ReadOp op{};
        std::size_t sequence = 0;
    };
    std::array<Entry, 16> queued{};
    std::span<const std::byte> source;
    std::span<const std::size_t> script{};
    bool newest_first = false;
    std::size_t active = 0;
    std::size_t peak = 0;
    std::size_t submitted = 0;
    std::size_t completed = 0;
    std::size_t fail_index = SIZE_MAX;
    bool fail_inline = false;
    std::byte* expected_direct = nullptr;

    std::optional<Completion> submit(ReadOp op) noexcept override {
        CHECK(op.slot < capacity() && !queued[op.slot].sequence);
        CHECK(op.block.read_offset % sector_bytes == 0);
        CHECK(op.buffer.size() == op.block.read_bytes);
        CHECK(op.buffer.size() % sector_bytes == 0);
        CHECK(reinterpret_cast<std::uintptr_t>(op.buffer.data()) % sector_bytes == 0);
        if (expected_direct) {
            CHECK(op.buffer.data() == expected_direct + op.block.dst_offset);
        }
        ++submitted;
        if (fail_inline && fails(op)) {
            ++completed;
            return Completion{op.slot, 0, 123};
        }
        queued[op.slot] = {op, submitted};
        peak = std::max(peak, ++active);
        return std::nullopt;
    }

    bool fails(const ReadOp& op) const noexcept {
        return op.block.logical_req_id == 1 && op.block.chunk_idx == fail_index;
    }

    Completion wait() noexcept override {
        CHECK(active);
        std::size_t slot = queued.size();
        if (completed < script.size()) {
            slot = script[completed];
        } else {
            for (std::size_t i = 0; i < queued.size(); ++i) {
                if (queued[i].sequence && (slot == queued.size() ||
                    (newest_first ? queued[i].sequence > queued[slot].sequence
                                  : queued[i].sequence < queued[slot].sequence))) {
                    slot = i;
                }
            }
        }
        CHECK(slot < queued.size() && queued[slot].sequence);
        const auto op = queued[slot].op;
        queued[slot] = {};
        --active;
        ++completed;
        if (fails(op)) {
            return {slot, 0, 123};
        }
        const auto start = static_cast<std::size_t>(op.block.read_offset);
        const auto bytes = start < source.size() ? std::min(source.size() - start, op.buffer.size()) : 0;
        if (bytes) {
            std::memcpy(op.buffer.data(), source.data() + start, bytes);
        }
        return {slot, bytes};
    }
};

void planner() {
    SubblockPlanner defaults;
    CHECK(defaults.chunk_bytes() == 512 * kib);
    CHECK(defaults.queue_depth() == 16);
    CHECK(defaults.chunk_count(0) == 0);
    CHECK(defaults.chunk_count(SIZE_MAX) == SIZE_MAX / (512 * kib) + 1);
    CHECK(!defaults.plan({1, 0, 0}, 0));
    CHECK(!defaults.plan({1, 0, 1}, SIZE_MAX));
    constexpr auto limit = std::uint64_t{1} << 63;
    CHECK(!defaults.plan({1, limit - 1, 2}, 0));
    CHECK(!defaults.valid({1, UINT64_MAX, 1}));
    const auto last = defaults.plan({1, limit - 1, 1}, 0);
    CHECK(last && last->read_offset == limit - sector_bytes && last->read_bytes == sector_bytes);

    for (auto [bytes, depth] : std::array<std::array<std::size_t, 2>, 6>{{
            {0,1}, {sector_bytes,0}, {4097,16}, {512,12}, {sector_bytes,SIZE_MAX}, {UINT32_MAX-4095u,1}
        }}) {
        bool threw = false;
        try {
            (void)SubblockPlanner{bytes, depth};
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    for (const auto chunk : {sector_bytes, 3 * sector_bytes, default_chunk_bytes}) {
        SubblockPlanner plan{chunk, 12};
        for (std::size_t start = 0; start < sector_bytes; ++start) {
            const LogicalSpan request{UINT64_MAX, (std::uint64_t{1} << 34) + start,
                                      2 * chunk + start};
            const auto count = plan.chunk_count(request.byte_len);
            CHECK(count == (start ? 3u : 2u));
            std::size_t dst = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const auto block = plan.plan(request, i);
                CHECK(block && block->chunk_idx == i && block->logical_req_id == UINT64_MAX);
                CHECK(block->dst_offset == dst && block->byte_len == std::min(chunk, request.byte_len - dst));
                CHECK(block->read_offset % sector_bytes == 0 && block->read_bytes % sector_bytes == 0);
                CHECK(block->read_offset + block->prefix_bytes == request.file_offset + dst);
                CHECK(block->prefix_bytes < sector_bytes);
                CHECK(block->read_bytes >= block->prefix_bytes + block->byte_len);
                CHECK(block->read_bytes - block->prefix_bytes - block->byte_len < sector_bytes);
                CHECK(block->read_bytes <= chunk + sector_bytes);
                dst += block->byte_len;
            }
            CHECK(dst == request.byte_len && !plan.plan(request, count));
        }
    }
}

void reconstruct(std::size_t length, std::size_t offset, Order order, std::size_t chunk) {
    const auto file = pattern(length + offset);
    std::vector<std::byte> output(length + 2, std::byte{0xff});
    Request request{42, offset, {output.data() + 1, length}};
    SubblockPlanner plan{chunk, 12};
    StreamPipeline pipeline{plan};
    ScriptedEngine engine{file};
    engine.newest_first = true;
    const auto count = (length + chunk - 1) / chunk;
    std::vector<unsigned> visits(count);
    std::size_t events = 0;
    const bool ok = pipeline.run(engine, {&request, 1}, [&](ChunkEvent event) noexcept {
        CHECK(event.logical_req_id == 42 && event.chunk_idx < count);
        CHECK(++visits[event.chunk_idx] == 1);
        CHECK(event.dst_offset == event.chunk_idx * chunk);
        CHECK(event.byte_len == std::min(chunk, length - event.dst_offset));
        CHECK(event.bytes.data() == request.destination.data() + event.dst_offset);
        CHECK(event.bytes.size() == event.byte_len);
        CHECK(!std::memcmp(event.bytes.data(), file.data() + offset + event.dst_offset, event.byte_len));
        if (order == Order::in_order) {
            CHECK(events == event.chunk_idx);
            CHECK(engine.completed == count); // LIFO holds chunk zero until the very end.
        } else {
            CHECK(engine.completed == events + 1);
            if (!events && count > 1) {
                CHECK(event.chunk_idx != 0);
            }
        }
        ++events;
    }, order);
    CHECK(ok && events == count && request.result.chunks_ready == count);
    CHECK(engine.submitted == count && engine.completed == count && engine.active == 0);
    CHECK(engine.peak == std::min(count, plan.queue_depth()));
    CHECK(request.result.bytes_ready == length);
    CHECK(output.front() == std::byte{0xff} && output.back() == std::byte{0xff});
    CHECK(std::equal(request.destination.begin(), request.destination.end(), file.begin() +
                     static_cast<std::ptrdiff_t>(offset)));
}

void reconstruction() {
    constexpr std::size_t sizes[] = {0, 1, 4 * kib, 512 * kib, 513 * kib, 66 * mib / 10, 28 * mib};
    for (const auto order : {Order::eager, Order::in_order}) {
        for (const auto size : sizes) {
            reconstruct(size, sector_bytes - 1, order, default_chunk_bytes);
        }
        reconstruct(131095, 0, order, 3 * sector_bytes);
        reconstruct(257 * kib + 1, 137, order, sector_bytes);
    }
    alignas(sector_bytes) std::array<std::byte, 4 * sector_bytes> aligned{};
    auto source = pattern(aligned.size());
    ScriptedEngine engine{source, 2};
    engine.expected_direct = aligned.data();
    StreamPipeline pipeline{SubblockPlanner{sector_bytes, 12}};
    Request request{1, 0, aligned};
    CHECK(pipeline.run(engine, {&request, 1}, [](ChunkEvent) noexcept {}));
    CHECK(engine.peak == 2 && std::equal(source.begin(), source.end(), aligned.begin()));
}

void streaming() {
    // Both requests finish index 1 before 0. Request 2 must flush even
    // though request 1 still has a gap, then each must flush 2 and 3 together.
    constexpr std::array<std::size_t, 8> slots{2, 3, 1, 0, 1, 0, 2, 3};
    constexpr int eager[] = {11, 21, 20, 10, 13, 23, 12, 22};
    constexpr int ordered[] = {20, 21, 10, 11, 12, 13, 22, 23};
    constexpr std::size_t flush_at[] = {3, 3, 4, 4, 7, 7, 8, 8};
    auto source = pattern(9 * sector_bytes);
    std::array<std::byte, 4 * sector_bytes> a{}, b{};
    std::array requests{Request{1, 0, a}, Request{2, a.size() + 3, b}};
    StreamPipeline pipeline{SubblockPlanner{sector_bytes, 4}};
    for (auto order : {Order::eager, Order::in_order}) {
        ScriptedEngine engine{source, 4};
        engine.script = slots;
        std::size_t i = 0;
        CHECK(pipeline.run(engine, requests, [&](ChunkEvent event) noexcept {
            CHECK(i < slots.size());
            const auto code = static_cast<int>(event.logical_req_id * 10 + event.chunk_idx);
            CHECK(code == (order == Order::eager ? eager[i] : ordered[i]));
            CHECK(engine.completed == (order == Order::eager ? i + 1 : flush_at[i]));
            const auto offset = event.logical_req_id == 1 ? 0 : a.size() + 3;
            CHECK(!std::memcmp(event.bytes.data(), source.data() + offset + event.dst_offset,
                               event.byte_len));
            ++i;
        }, order));
        CHECK(i == slots.size() && engine.peak == 4);
        CHECK(requests[0].result.bytes_ready == a.size() && requests[1].result.bytes_ready == b.size());
    }
}

void cancellation() {
    auto source = pattern(20 * sector_bytes);
    std::array<std::byte, 10 * sector_bytes> a{}, b{};
    StreamPipeline pipeline{SubblockPlanner{sector_bytes, 4}};
    for (auto order : {Order::eager, Order::in_order}) {
        std::stop_source stop;
        ScriptedEngine engine{source, 4};
        std::array requests{Request{1, 0, a, stop.get_token()}, Request{2, a.size(), b}};
        CHECK(!pipeline.run(engine, requests, [&](ChunkEvent event) noexcept {
            if (event.logical_req_id == 1 && event.chunk_idx == 1) {
                CHECK(stop.request_stop());
            }
        }, order));
        CHECK(requests[0].result.status == Status::cancelled);
        CHECK(requests[0].result.chunks_ready == 2 && requests[0].result.bytes_ready == 8192);
        CHECK(requests[1].result.status == Status::success && requests[1].result.bytes_ready == b.size());
        CHECK(engine.active == 0 && engine.completed == engine.submitted && engine.submitted < 20);
        CHECK(!pipeline.run(engine, {requests.data(), 1}, [](ChunkEvent) noexcept { CHECK(false); }));
        CHECK(requests[0].result.status == Status::cancelled && requests[0].result.bytes_ready == 0);
        requests[0].cancellation = {};
        CHECK(pipeline.run(engine, requests, [](ChunkEvent) noexcept {}, order));
        CHECK(requests[0].result.bytes_ready == a.size() && engine.active == 0);
    }

    // Stop during a multi-event ordered flush, with other reads in flight.
    std::stop_source stop;
    ScriptedEngine engine{source, 4};
    constexpr std::array<std::size_t, 3> slots{1, 2, 0};
    engine.script = slots;
    Request request{1, 0, a, stop.get_token()};
    CHECK(!pipeline.run(engine, {&request, 1}, [&](ChunkEvent event) noexcept {
        CHECK(event.chunk_idx == 0 && engine.completed == 3);
        stop.request_stop();
    }, Order::in_order));
    CHECK(request.result.chunks_ready == 1 && request.result.status == Status::cancelled);
    CHECK(engine.active == 0 && engine.submitted == 6);
}

void errors() {
    auto source = pattern(20 * sector_bytes);
    std::array<std::byte, 10 * sector_bytes> a{}, b{};
    StreamPipeline pipeline{SubblockPlanner{sector_bytes, 4}};
    for (const auto order : {Order::eager, Order::in_order}) {
        for (const auto immediate : {true, false}) {
            ScriptedEngine engine{source, 4};
            engine.fail_index = 2;
            engine.fail_inline = immediate;
            std::array requests{Request{1, 0, a}, Request{2, a.size(), b}, Request{3, UINT64_MAX, {}}};
            CHECK(!pipeline.run(engine, requests, [](ChunkEvent event) noexcept {
                CHECK(event.logical_req_id == 2 || (event.logical_req_id == 1 && event.chunk_idx < 2));
            }, order));
            const auto& failure = requests[0].result;
            CHECK(failure.status == Status::io_error && failure.native_error == 123);
            CHECK(failure.failed_chunk == 2 && failure.chunks_ready == (immediate ? 1u : 2u));
            CHECK(requests[1].result.status == Status::success && requests[1].result.bytes_ready == b.size());
            CHECK(requests[2].result.status == Status::invalid_range);
            CHECK(engine.submitted == engine.completed && engine.active == 0);
            engine.fail_index = SIZE_MAX;
            CHECK(pipeline.run(engine, {requests.data(), 2}, [](ChunkEvent) noexcept {}, order));
        }
        ScriptedEngine truncated{source, 1};
        Request past_eof{1, a.size() + 1, a};
        CHECK(!pipeline.run(truncated, {&past_eof, 1}, [](ChunkEvent) noexcept {}, order));
        CHECK(past_eof.result.status == Status::short_read && past_eof.result.failed_chunk == 9);
        CHECK(past_eof.result.bytes_ready == a.size() - sector_bytes && !truncated.active);
    }

    ScriptedEngine blocked{source};
    blocked.newest_first = true;
    blocked.fail_index = 0;
    Request request{1, 0, a};
    CHECK(!pipeline.run(blocked, {&request, 1}, [](ChunkEvent) noexcept { CHECK(false); },
                        Order::in_order));
    CHECK(request.result.status == Status::io_error && blocked.active == 0);
}

void file() {
    constexpr std::size_t offset = 4119;
    const auto source = pattern(66 * mib / 10 + offset);
    const TestFile fixture{"subblock-file-test.bin", source};
    FileEngine engine{fixture.path, 12};
    StreamPipeline pipeline;
    std::vector<std::byte> output(source.size() - offset);
    Request request{7, offset, output};
    for (const auto order : {Order::eager, Order::in_order}) {
        std::fill(output.begin(), output.end(), std::byte{0xff});
        std::array<bool, 14> seen{};
        std::size_t events = 0;
        CHECK(pipeline.run(engine, {&request, 1}, [&](ChunkEvent event) noexcept {
            CHECK(event.chunk_idx < seen.size() && !seen[event.chunk_idx]);
            CHECK(order == Order::eager || event.chunk_idx == events);
            CHECK(!std::memcmp(event.bytes.data(), source.data() + offset + event.dst_offset,
                               event.bytes.size()));
            seen[event.chunk_idx] = true;
            ++events;
        }, order));
        CHECK(events == seen.size() && request.result.bytes_ready == output.size());
        CHECK(std::equal(output.begin(), output.end(), source.begin() + offset));
    }
    std::stop_source stop;
    request.cancellation = stop.get_token();
    CHECK(!pipeline.run(engine, {&request, 1}, [&](ChunkEvent) noexcept { stop.request_stop(); }));
    CHECK(request.result.status == Status::cancelled && request.result.chunks_ready == 1);
    request.cancellation = {};
    request.file_offset = source.size() - 1;
    request.destination = std::span{output}.first(2);
    CHECK(!pipeline.run(engine, {&request, 1}, [](ChunkEvent) noexcept { CHECK(false); }));
    CHECK(request.result.status == Status::short_read);
    request.file_offset = source.size() + sector_bytes;
    CHECK(!pipeline.run(engine, {&request, 1}, [](ChunkEvent) noexcept { CHECK(false); }));
    CHECK(request.result.status == Status::short_read);
    request.file_offset = 0;
    CHECK(pipeline.run(engine, {&request, 1}, [](ChunkEvent) noexcept {}));
    CHECK(output[0] == source[0] && output[1] == source[1]);
}

void simulator() {
    // Three 4 KiB reads with 200 ns preparation and 1,024 ns link time.
    // QD 2 hides preparation of the next reads. H2D costs 2,058 ns per chunk.
    const SimConfig config{4, 2, 200, 0, 0, 0, 10};
    SimulatedEngine device{2, config};
    std::array<std::byte, 3 * sector_bytes> output{};
    StreamPipeline pipeline{SubblockPlanner{sector_bytes, 2}};
    Request request{1, 0, output};
    CHECK(pipeline.run(device, {&request, 1}, [&](ChunkEvent event) noexcept {
        device.transfer(event.bytes.size());
    }));
    const auto streamed = device.timing();
    CHECK(streamed.read_ns == 3272 && streamed.transfer_busy_ns == 6174 && streamed.total_ns == 7398);
    CHECK(streamed.overlap_percent() > 62.59 && streamed.overlap_percent() < 62.60);
    device.reset(0);
    CHECK(pipeline.run(device, {&request, 1}, [](ChunkEvent) noexcept {}));
    device.transfer(output.size());
    const auto batch = device.timing();
    CHECK(batch.read_ns == 3272 && batch.transfer_busy_ns == 6154 && batch.total_ns == 9426);
    CHECK(batch.overlap_percent() == 0 && streamed.total_ns < batch.total_ns);
    SimulatedEngine serial{1, config};
    CHECK(pipeline.run(serial, {&request, 1}, [](ChunkEvent) noexcept {}));
    CHECK(serial.timing().read_ns == 3672);

    SimulatedEngine noisy{2};
    auto trial = [&](std::uint64_t seed) {
        noisy.reset(seed);
        CHECK(pipeline.run(noisy, {&request, 1}, [&](ChunkEvent event) noexcept {
            noisy.transfer(event.byte_len);
        }));
        return noisy.timing().total_ns;
    };
    const auto baseline = trial(78);
    CHECK(trial(79) != baseline && trial(78) == baseline);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "planner") planner();
    else if (name == "reconstruction") reconstruction();
    else if (name == "streaming") streaming();
    else if (name == "cancellation") cancellation();
    else if (name == "errors") errors();
    else if (name == "file") file();
    else if (name == "simulator") simulator();
    else return 1;
}
