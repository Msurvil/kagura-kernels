// SPDX-License-Identifier: MIT
#include <msgpack/msgpack.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

using namespace msgpack;
using Batch = std::array<std::array<std::byte, 32 * 4>, 8>;
constexpr std::uint64_t first_id = UINT64_C(1) << 40;
constexpr std::string_view model = "decoder-7b";

struct Frame {
    std::array<std::byte, 2048> storage;
    std::size_t size;
};

void require(bool success) {
    if (!success) {
        std::cerr << "Invalid benchmark frame\n";
        std::abort();
    }
}

void check(ErrorCode error) { require(error == ErrorCode::Ok); }

Batch make_batch() {
    Batch batch{};
    std::uint32_t token = 42;
    for (auto& row : batch) {
        for (std::size_t i = 0; i < row.size(); i += 4) {
            token = (token * 31 + 17) % 128000;
            for (unsigned j = 0; j < 4; ++j)
                row[i + j] = static_cast<std::byte>((token >> (8 * j)) & 255u);
        }
    }
    return batch;
}

void encode(Frame& frame, std::uint64_t id, const Batch& batch) {
    MsgPackWriter w(frame.storage);
    check(w.write_map_header(4));
    check(w.write_string("request_id"));
    check(w.write_uint(id));
    check(w.write_string("model"));
    check(w.write_string(model));
    check(w.write_string("temperature"));
    check(w.write_float(0.75f));
    check(w.write_string("batch"));
    check(w.write_array_header(batch.size()));
    for (std::size_t i = 0; i < batch.size(); ++i) {
        check(w.write_map_header(3));
        check(w.write_string("sequence"));
        check(w.write_uint(1000 + i));
        check(w.write_string("position"));
        check(w.write_uint(512 + 32 * i));
        check(w.write_string("tokens"));
        check(w.write_bin(batch[i]));
    }
    frame.size = w.size();
}

std::uint64_t decode(const Frame& frame) {
    MsgPackReader r(Bytes(frame.storage).first(frame.size));
    std::uint32_t n = 0;
    std::uint64_t id = 0;
    float temp = 0;
    const auto expect = [&](std::string_view expected) {
        std::string_view text;
        check(r.read_string(text));
        require(text == expected);
    };
    check(r.read_map_header(n));
    require(n == 4);
    expect("request_id");
    check(r.read_uint(id));
    expect("model");
    expect(model);
    expect("temperature");
    check(r.read_float(temp));
    require(temp == 0.75f);
    expect("batch");
    check(r.read_array_header(n));
    require(n == Batch{}.size());
    std::uint64_t checksum = id;
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t fields = 0;
        std::uint64_t sequence = 0, position = 0;
        Bytes tokens;
        check(r.read_map_header(fields));
        require(fields == 3);
        expect("sequence");
        check(r.read_uint(sequence));
        expect("position");
        check(r.read_uint(position));
        expect("tokens");
        check(r.read_bin(tokens));
        require(tokens.size() == 32 * 4);
        checksum += sequence + position + std::to_integer<unsigned>(tokens.front());
    }
    require(r.at_end());
    return checksum;
}

template<class Operation>
void measure(std::string_view name, std::size_t bytes, Operation operation) {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t iterations = 200000;
    std::array<double, 7> samples{};
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < 4096; ++i) checksum += operation(i);
    for (auto& ns : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            checksum += operation(i);
            // Keep each frame visible to the compiler across iterations.
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    const double ns = samples[samples.size() / 2];
    std::cout << std::fixed << std::setprecision(2) << name << "  "
              << 1000.0 / ns << " M msgs/s  " << static_cast<double>(bytes) / ns
              << " GB/s  " << ns << " ns/msg  checksum " << checksum << '\n';
}

} // namespace

int main() {
    const auto batch = make_batch();
    std::array<Frame, 64> frames{};
    for (std::size_t i = 0; i < frames.size(); ++i) {
        encode(frames[i], first_id + i, batch);
        require(frames[i].size == frames[0].size);
        require(decode(frames[i]) == decode(frames[0]) + i);
    }
    const auto bytes = frames.front().size;
    std::cout << "8 sequences x 32 packed token IDs, " << bytes
              << " bytes/msg, median of 7 x 200000 messages\n";
    measure("encode", bytes, [&](std::size_t i) {
        auto& frame = frames[i % frames.size()];
        encode(frame, first_id + i, batch);
        return frame.size + std::to_integer<unsigned>(frame.storage[frame.size - 1]);
    });
    measure("decode", bytes, [&](std::size_t i) { return decode(frames[i % frames.size()]); });
}
