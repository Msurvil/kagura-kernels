// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <bit>
#include <limits>

namespace {

using namespace wddm;
using test::Bytes;
using test::expect;

constexpr auto bits = std::bit_cast<std::array<std::byte, 16>>(
    std::array<std::uint32_t, 4>{0x80000000U, 0x7fc00001U, 0xff800000U, 0x01234567U});
constexpr auto input = std::span<const std::byte>(bits);

void alignment() {
    Bytes dst(32);
    for (std::size_t bytes : {1, 4095, 4096, 4097, 65536, 524288}) {
        HostRing ring(dst, {5, bytes});
        const auto stride = ring.slot_stride();
        CHECK(stride >= bytes && stride - bytes < slot_alignment);
        for (std::size_t i = 0; i < ring.config().slots; ++i) {
            CHECK(reinterpret_cast<std::uintptr_t>(ring.slot_data(i)) % 4096 == 0);
            CHECK(ring.slot_data(i) == ring.slot_data(0) + i * stride);
        }
        expect<std::out_of_range>([&] { (void)ring.slot_data(5); });
    }
}

void config() {
    Bytes dst;
    constexpr auto huge = (std::numeric_limits<std::size_t>::max)();
    for (Config cfg : {Config{0}, Config{1, 0}, Config{1, 1, 0}}) {
        expect<std::invalid_argument>([&] { HostRing ring(dst, cfg); });
    }
    for (Config cfg : {Config{1, huge}, Config{huge, 1}, Config{2, 1, huge}}) {
        expect<std::length_error>([&] { HostRing ring(dst, cfg); });
    }
}

void bounds() {
    Bytes dst(32, test::guard);
    HostRing ring(dst, {1, 8, 1});
    const Chunk valid{input.first(8), 24};
    const auto before = ring.submit({&valid, 1});
    for (Chunk invalid : {Chunk{bits, 17}, Chunk{{}, 33},
                          Chunk{input.first(1), (std::numeric_limits<std::size_t>::max)()}}) {
        const Chunk batch[]{valid, invalid};
        expect<std::out_of_range>([&] { (void)ring.submit(batch); });
        expect<std::out_of_range>([&] { (void)ring.try_submit(batch); });
        expect<std::out_of_range>([&] { reference_copy(dst, batch); });
    }
    CHECK(ring.pending() == 1 && !ring.ready(before));
    CHECK(ring.statistics().submissions == 1);
    CHECK(dst == Bytes(32, test::guard));
    ring.wait(before);
    CHECK(std::equal(dst.begin() + 24, dst.end(), bits.begin()));
}

void empty() {
    HostRing empty_ring({}, {1, 1});
    CHECK(empty_ring.ready(empty_ring.submit({})));
    Bytes dst(16);
    HostRing ring(dst, {1, 16});
    const Chunk nothing[]{{{}, 0}, {{}, dst.size()}};
    const auto initial = ring.try_submit(nothing);
    CHECK(initial && !initial->sequence());
    const Chunk nonempty[]{{bits, 0}};
    const auto first = ring.submit(nonempty);
    CHECK(ring.try_submit(nothing)->sequence() == first.sequence());
    CHECK(!ring.ready(ring.submit({})));
    ring.drain();
    ring.drain();
    CHECK(ring.statistics().copies == 1 && ring.statistics().bytes == 16);
}

void coalescing() {
    const Chunk batch[]{{input.last(5), 1}, {{}, 32}, {input.first(4), 6},
                        {input.subspan(5, 7), 10}, {bits, 32}};
    Bytes expected(48, test::guard);
    reference_copy(expected, batch);
    for (bool merge : {false, true}) {
        Bytes dst(48, test::guard);
        HostRing ring(dst, {2, 32, 2, merge});
        const auto fence = ring.submit(batch);
        CHECK(fence.sequence() == (merge ? 1u : 2u));
        CHECK(ring.statistics().copies == (merge ? 2u : 4u));
        CHECK(ring.statistics().bytes == 32);
        ring.wait(fence);
        CHECK(dst == expected);
    }
    // The descriptor budget is full after the first chunk, but it can grow.
    HostRing one(expected, {1, 16, 1});
    CHECK(one.try_submit(std::span(batch).first<4>()).has_value());
    CHECK(one.statistics().copies == 1);
}

void splitting() {
    Bytes expected(48, test::guard);
    const Chunk batch[]{{input.first(3), 0}, {bits, 3}, {bits, 25}};
    reference_copy(expected, batch);
    for (std::size_t size : {1, 2, 3, 7, 16, 19, 35, 36}) {
        for (std::size_t slots : {1, 2, 3}) {
            Bytes dst(48, test::guard);
            HostRing ring(dst, {slots, size, 1});
            const auto fence = ring.submit(batch);
            const auto required = (19 + size - 1) / size + (16 + size - 1) / size;
            CHECK(fence.sequence() == required);
            CHECK(ring.statistics().copies == required);
            CHECK(ring.statistics().bytes == 35);
            CHECK(ring.pending() == (std::min)(required, slots));
            ring.wait(fence);
            CHECK(dst == expected);
        }
    }
}

void backpressure() {
    Bytes dst(48, test::guard);
    HostRing ring(dst, {2, 16, 1});
    Bytes source(input.begin(), input.end());
    const auto post = [&](std::size_t offset) {
        const Chunk batch[]{{source, offset}};
        return ring.try_submit(batch);
    };
    const auto first = post(0);
    CHECK(first && post(16));
    source.assign(16, std::byte{42});
    CHECK(!post(32));
    CHECK(!ring.ready(*first));
    CHECK(dst == Bytes(48, test::guard));
    const Chunk too_many[]{{input.first(4), 0}, {input.first(4), 5}};
    const Chunk too_big[]{{bits, 0}, {input.first(1), 16}};
    expect<std::length_error>([&] { (void)ring.try_submit(too_many); });
    expect<std::length_error>([&] { (void)ring.try_submit(too_big); });
    CHECK(ring.pending() == 2 && ring.statistics().stalls == 0);
    ring.wait(*first);
    CHECK(post(32));
    CHECK(ring.ready(*first) && ring.pending() == 2);
    ring.drain();
    CHECK(std::equal(input.begin(), input.end(), dst.begin()));
    CHECK(std::equal(input.begin(), input.end(), dst.begin() + 16));
    CHECK(std::equal(source.begin(), source.end(), dst.begin() + 32));
}

void fences() {
    Bytes dst(48);
    HostRing ring(dst, {2, 16});
    HostRing other({}, {1, 1});
    const Chunk batch[]{{bits, 0}};
    const auto first = ring.submit(batch);
    const auto second = ring.submit(batch);
    expect<std::invalid_argument>([&] { other.wait(first); });
    expect<std::invalid_argument>([&] { (void)other.ready(second); });
    const auto last = ring.submit(batch);
    CHECK(ring.statistics().stalls == 1);
    CHECK(ring.ready(first) && !ring.ready(second));
    ring.wait(second);
    CHECK(ring.pending() == 1 && !ring.ready(last));
    ring.wait(first);
    CHECK(ring.pending() == 1);
    ring.wait(last);
    CHECK(ring.ready(last) && ring.ready(second) && !ring.pending());

    std::optional<HostRing> reused;
    reused.emplace(dst, Config{1, 16});
    const auto stale = reused->submit(batch);
    reused.emplace(dst, Config{1, 16});
    const auto current = reused->submit(batch);
    CHECK(current.sequence() == stale.sequence());
    expect<std::invalid_argument>([&] { reused->wait(stale); });
    CHECK(!reused->ready(current));
}

void overlap() {
    Bytes expected(64, test::guard);
    const Chunk batch[]{{bits, 31}, {bits, 15}, {input.last(8), 17}, {bits, 18},
                        {input.first(6), 34}, {input.last(6), 34}, {bits, 0}};
    reference_copy(expected, batch);
    for (bool merge : {false, true}) {
        Bytes dst(64, test::guard);
        {
            HostRing ring(dst, {3, 18, 3, merge});
            (void)ring.submit(batch);
        } // destruction must finish queued copies
        CHECK(dst == expected);
    }
}

void fragmentation() {
    // Mix split chunks, holes and repeated writes in one stream. Tiny capacities
    // force both limits to bind, often in the middle of a single batch.
    for (bool merge : {false, true}) {
        for (std::size_t limit : {1, 2, 5}) {
            Bytes dst(127, test::guard);
            auto expected = dst;
            HostRing ring(dst, {3, 23, limit, merge});
            for (std::size_t i = 0; i < 1000; ++i) {
                std::array<Chunk, 13> batch{};
                std::size_t end = i % 43;
                for (std::size_t j = 0; j < batch.size(); ++j) {
                    const auto n = (7 * i + 11 * j) % 17;
                    const auto offset = (j % 3 && end + n <= dst.size())
                        ? end : (i * 31 + j * 23) % (dst.size() - n + 1);
                    batch[j] = {input.subspan((i + j) % (17 - n), n), offset};
                    end = offset + n;
                }
                reference_copy(expected, batch);
                ring.wait(ring.submit(batch));
                CHECK(dst == expected);
            }
        }
    }
}

// Simulate a partially issued DMA and completion API failures. Even a single
// write to the staging buffer after an error could corrupt an in-flight read.
class FaultRing final : public Ring {
public:
    enum class Mode { submit_error, query_error, wait_error, completed };
    explicit FaultRing(Mode mode) : Ring(16, {1, 16}), mode_(mode) {}

private:
    std::byte* storage() const noexcept override { return data_.data(); }
    void enqueue(std::size_t, std::span<const Segment>) override {
        if (mode_ == Mode::submit_error) {
            throw std::runtime_error("enqueue");
        }
    }
    bool complete(std::size_t, bool block) override {
        if (mode_ == Mode::query_error || (block && mode_ == Mode::wait_error)) {
            throw std::runtime_error("completion");
        }
        return mode_ == Mode::completed;
    }
    Mode mode_;
    alignas(slot_alignment) mutable std::array<std::byte, slot_alignment> data_{};
};

void failures() {
    using Mode = FaultRing::Mode;
    const Chunk first[]{{bits, 0}};
    const Chunk next[]{{input.last(4), 0}};
    for (auto mode : {Mode::submit_error, Mode::query_error, Mode::wait_error}) {
        FaultRing ring(mode);
        expect<std::runtime_error>([&] {
            (void)ring.submit(first);
            (void)ring.submit(next);
        });
        expect<std::logic_error>([&] { (void)ring.try_submit(next); });
        expect<std::logic_error>([&] { (void)ring.submit(next); });
        expect<std::logic_error>([&] { ring.drain(); });
        CHECK(std::equal(input.begin(), input.end(), ring.slot_data(0)));
    }
    FaultRing completed(Mode::completed);
    const auto old = completed.submit(first);
    CHECK(completed.try_submit(next));
    CHECK(completed.ready(old) && completed.pending() == 1);
    CHECK(completed.statistics().stalls == 0);
}

void parity_50000() {
    Bytes dst(test::capacity, test::guard);
    HostRing ring(dst, test::stress_config);
    test::parity(ring, [&](Bytes& out) { out = dst; });
}

} // namespace

int main(int argc, char** argv) try {
    struct Case {
        std::string_view name;
        void (*run)();
    };
    const Case cases[] = {{"alignment", alignment}, {"config", config}, {"bounds", bounds},
                          {"empty", empty}, {"coalescing", coalescing}, {"splitting", splitting},
                          {"backpressure", backpressure}, {"fences", fences}, {"overlap", overlap},
                          {"fragmentation", fragmentation}, {"failures", failures},
                          {"parity_50000", parity_50000}};
    for (const auto& scenario : cases) {
        if (argc == 2 && scenario.name == argv[1]) {
            scenario.run();
            return 0;
        }
    }
    throw std::invalid_argument("unknown test case");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
