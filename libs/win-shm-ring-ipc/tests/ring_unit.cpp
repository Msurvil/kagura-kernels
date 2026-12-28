// SPDX-License-Identifier: MIT
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

using namespace win_shm_ring;
using namespace std::chrono_literals;
using test::bytes;

namespace {
static_assert(alignof(ControlHeader) == 64 && sizeof(ControlHeader) == 256);
static_assert(offsetof(ControlHeader, head) == 64 && offsetof(ControlHeader, tail) == 128);
static_assert(offsetof(ControlHeader, closed) == 192 && offsetof(ControlHeader, error) == 196);
static_assert(!std::is_copy_constructible_v<ShmRegion>);
static_assert(!std::is_copy_constructible_v<ShmRingProducer>);
static_assert(!std::is_copy_constructible_v<ShmRingConsumer>);

template<class Operation>
void rejects(Operation operation) {
    try {
        operation();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("unexpected success");
}

void check_result(Result result, Status expected, std::size_t count = 0) {
    CHECK(result.status == expected);
    CHECK(result.count == count);
}

void layout_and_validation() {
    rejects([] { ShmRegion::anonymous({0, 1}); });
    rejects([] { ShmRegion::anonymous({3, 1}); });
    rejects([] { ShmRegion::anonymous({8, 0}); });
    rejects([] { ShmRegion::anonymous({8, 3, Mode::framed}); });
    rejects([] { ShmRegion::create("", {8, 4}); });
    rejects([] { ShmRegion::create("a/b", {8, 4}); });

    const auto name = test::unique_name();
    const Config config{8, 16};
    {
        auto owner = ShmRegion::create(name, config);
        rejects([&] { ShmRegion::create(name, config); });
        CHECK(owner.size() == 256 + 8 * 16);
        CHECK(reinterpret_cast<std::uintptr_t>(&owner.header()) % 64 == 0);
        CHECK(owner.config() == config);

        // Inject faults in an idle mapping to exercise the real attach path.
        auto& h = const_cast<ControlHeader&>(owner.header());
        const auto reject_open = [&] { rejects([&] { ShmRegion::open(name); }); };
        h.magic.store(0, std::memory_order_release);
        reject_open();
        h.magic.store(abi_magic, std::memory_order_release);
        ++h.version;
        reject_open();
        --h.version;
        h.capacity = 7;
        reject_open();
        h.capacity = config.capacity;
        h.slot_size = 0;
        reject_open();
        h.slot_size = config.slot_size;
        h.mode = static_cast<Mode>(0);
        reject_open();
        h.mode = config.mode;
        ++h.region_bytes;
        reject_open();
        h.capacity = 65536;
        h.region_bytes = sizeof(h) + h.capacity * h.slot_size;
        reject_open(); // internally consistent but exceeds the actual mapping
        h.capacity = config.capacity;
        h.region_bytes = owner.size();
        h.closed.store(2, std::memory_order_release);
        reject_open();
        h.closed.store(0, std::memory_order_release);
        h.head.store(9, std::memory_order_release);
        reject_open();
        rejects([&] { ShmRingConsumer invalid(owner); });
        h.head.store(0, std::memory_order_release);

        auto moved = std::move(owner);
        rejects([&] { ShmRingProducer invalid(owner); });
        auto peer = ShmRegion::anonymous({1, 4});
        peer = ShmRegion::open("/" + name);
        CHECK(peer.config() == config);
        CHECK(&peer.header() != &moved.header());
        ShmRingProducer producer(moved);
        ShmRingConsumer consumer(peer);
        std::array<std::byte, 16> in{std::byte{42}}, out{};
        CHECK(producer.try_push(in));
        CHECK(consumer.try_pop(out));
        CHECK(in == out);
    }
    rejects([&] { ShmRegion::open(name); });
}

void fixed_and_batches() {
    auto region = ShmRegion::anonymous({4, 4});
    auto& h = const_cast<ControlHeader&>(region.header());
    const auto near_wrap = std::numeric_limits<std::uint64_t>::max() - 1;
    h.head.store(near_wrap, std::memory_order_relaxed);
    h.tail.store(near_wrap, std::memory_order_relaxed);
    ShmRingProducer producer(region);
    ShmRingConsumer consumer(region);
    std::uint32_t single = 0;
    std::array<std::uint32_t, 6> input{1, 2, 3, 4, 5, 6};
    std::array<std::uint32_t, 6> output{};
    check_result(consumer.try_pop(bytes(single)), Status::empty);
    check_result(producer.try_push(bytes(input)), Status::invalid_size);
    check_result(consumer.try_pop({}), Status::invalid_size);
    check_result(producer.try_push_batch(bytes(input).first(3)), Status::invalid_size);
    check_result(consumer.try_pop_batch(bytes(output).first(3)), Status::invalid_size);
    check_result(producer.try_push_frame({}), Status::wrong_mode);
    check_result(consumer.try_pop_frame({}), Status::wrong_mode);
    check_result(producer.try_push_batch({}), Status::ok);
    check_result(consumer.try_pop_batch({}), Status::ok);

    check_result(producer.try_push_batch(bytes(input)), Status::ok, 4);
    CHECK(h.head.load(std::memory_order_acquire) == 2);
    check_result(producer.try_push(bytes(single)), Status::full);
    check_result(producer.try_push_batch(bytes(input)), Status::full);
    check_result(consumer.try_pop_batch(bytes(output).first(12)), Status::ok, 3);
    CHECK(output[0] == 1 && output[1] == 2 && output[2] == 3 && output[3] == 0);
    check_result(producer.try_push_batch(bytes(input).last(8)), Status::ok, 2);
    check_result(consumer.try_pop(bytes(single)), Status::ok, 1);
    CHECK(single == 4);
    check_result(consumer.try_pop_batch(bytes(output)), Status::ok, 2);
    CHECK(output[0] == 5 && output[1] == 6 && output[2] == 3);
    check_result(consumer.try_pop_batch(bytes(output)), Status::empty);
    CHECK(h.head.load(std::memory_order_acquire) == h.tail.load(std::memory_order_acquire));
}

void frames() {
    auto region = ShmRegion::anonymous({4, 8, Mode::framed});
    ShmRingProducer producer(region);
    ShmRingConsumer consumer(region);
    std::array<std::byte, 29> input{}, output{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<std::byte>(i + 1);
    }
    check_result(producer.try_push({}), Status::wrong_mode);
    check_result(consumer.try_pop_batch({}), Status::wrong_mode);
    check_result(producer.try_push_frame(input), Status::invalid_size);
    check_result(producer.try_push_frame({}), Status::ok);
    check_result(consumer.try_pop_frame({}), Status::ok);
    const auto twelve = std::span(input).first(12);
    check_result(producer.try_push_frame(twelve), Status::ok, 12);
    check_result(producer.try_push_frame(std::span(input).first(13)), Status::full);
    check_result(consumer.try_pop_frame(std::span(output).first(11)), Status::buffer_too_small, 12);
    check_result(consumer.try_pop_frame(output), Status::ok, 12);
    CHECK(std::equal(twelve.begin(), twelve.end(), output.begin()));
    CHECK(output[12] == std::byte{});

    // Start in the last slot, occupy every slot, then retry a short read.
    const auto maximum = std::span(input).first(28);
    check_result(producer.wait_push(maximum, 1s), Status::ok, 28);
    check_result(producer.try_push_frame({}), Status::full);
    check_result(consumer.wait_pop({}, 1s), Status::buffer_too_small, 28);
    check_result(consumer.wait_pop(output, 1s), Status::ok, 28);
    CHECK(std::equal(maximum.begin(), maximum.end(), output.begin()));
    check_result(consumer.try_pop_frame(output), Status::empty);

    auto narrow = ShmRegion::anonymous({2, 4, Mode::framed});
    ShmRingProducer writer(narrow);
    ShmRingConsumer reader(narrow);
    CHECK(writer.try_push_frame({}) && reader.try_pop_frame({}));
    CHECK(writer.try_push_frame(maximum.first(4)));
    output.fill(std::byte{});
    CHECK(reader.try_pop_frame(output));
    CHECK(std::equal(input.begin(), input.begin() + 4, output.begin()));

    // A frame may not extend beyond the published head.
    CHECK(writer.try_push_frame({}));
    auto* storage = reinterpret_cast<std::byte*>(const_cast<ControlHeader*>(&narrow.header()));
    const std::uint32_t bad_length = 1;
    std::memcpy(storage + sizeof(ControlHeader) + 4, &bad_length, sizeof(bad_length));
    check_result(reader.try_pop_frame(output), Status::error);
    CHECK(writer.error_code() != 0);
}

void queued_frames() {
    // Seven-byte slots leave most length prefixes unaligned. Fill the ring
    // before each read to exercise cached head and tail with multiple frames.
    auto region = ShmRegion::anonymous({8, 7, Mode::framed});
    ShmRingProducer producer(region);
    ShmRingConsumer consumer(region);
    std::array<std::byte, 24> input{}, output{};
    constexpr auto length = [](unsigned sequence) { return (sequence * 11U) % 25U; };
    unsigned sent = 0;
    for (unsigned received = 0; received < 4096; ++received) {
        while (sent < 4096) {
            input.fill(static_cast<std::byte>(sent & 255U));
            auto result = producer.try_push_frame(std::span(input).first(length(sent)));
            if (result.status == Status::full) {
                break;
            }
            check_result(result, Status::ok, length(sent));
            ++sent;
        }
        check_result(consumer.try_pop_frame(output), Status::ok, length(received));
        for (auto value : std::span(output).first(length(received))) {
            CHECK(value == static_cast<std::byte>(received & 255U));
        }
    }
    check_result(consumer.try_pop_frame(output), Status::empty);
}

void waits_and_shutdown() {
    auto region = ShmRegion::anonymous({1, 4});
    ShmRingProducer producer(region);
    ShmRingConsumer consumer(region);
    std::uint32_t input = 77, output = 0;
    check_result(consumer.wait_pop(bytes(output), 0ns), Status::timeout);
    CHECK(producer.wait_push(bytes(input), 0ns));
    const auto start = std::chrono::steady_clock::now();
    check_result(producer.wait_push(bytes(input), 1ms), Status::timeout);
    CHECK(std::chrono::steady_clock::now() - start >= 1ms);

    std::stop_source source;
    std::jthread cancel([&] {
        std::this_thread::sleep_for(2ms);
        source.request_stop();
    });
    check_result(producer.wait_push(bytes(input), 3s, source.get_token()), Status::cancelled);
    check_result(consumer.wait_pop(bytes(output), 3s, source.get_token()), Status::cancelled);
    producer.close();
    CHECK(consumer.is_closed());
    check_result(producer.wait_push(bytes(input), 1s), Status::closed);
    check_result(consumer.wait_pop(bytes(output), 1s), Status::ok, 1);
    CHECK(output == input);
    check_result(consumer.wait_pop(bytes(output), 1s), Status::closed);

    auto second = ShmRegion::anonymous({1, 4});
    ShmRingProducer writer(second);
    ShmRingConsumer reader(second);
    reader.fail(23);
    writer.fail(42);
    CHECK(writer.error_code() == 23 && reader.error_code() == 23);
    check_result(writer.wait_push(bytes(input), 1s), Status::error);
    check_result(reader.wait_pop(bytes(output), 1s), Status::error);
}
} // namespace

int main() {
    return test::run([] {
        layout_and_validation();
        fixed_and_batches();
        frames();
        queued_frames();
        waits_and_shutdown();
    });
}
