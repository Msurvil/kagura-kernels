// SPDX-License-Identifier: MIT
#include "test_support.hpp"

#include <array>
#include <thread>

using namespace win_shm_ring;
using test::bytes;

namespace {
constexpr std::uint64_t messages = 1'000'000;

struct Message {
    std::uint64_t sequence;
    std::array<std::byte, 52> payload;
    std::uint32_t checksum;
};
static_assert(sizeof(Message) == 64 && offsetof(Message, checksum) == 60);

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto entry = i;
        for (int bit = 0; bit != 8; ++bit) {
            entry = (entry >> 1) ^ ((entry & 1U) ? 0xedb88320U : 0U);
        }
        table[i] = entry;
    }
    return table;
}();

std::uint32_t crc32(Message& message) {
    std::uint32_t crc = 0xffffffffU;
    for (auto value : bytes(message).first(offsetof(Message, checksum))) {
        crc = (crc >> 8) ^ crc_table[(crc ^ std::to_integer<unsigned>(value)) & 0xffU];
    }
    return ~crc;
}

void stress() {
    auto region = ShmRegion::anonymous({1024, sizeof(Message)});
    std::jthread writer([&](std::stop_token stop) {
        ShmRingProducer producer(region);
        Message message{};
        for (std::uint64_t i = 0; i < messages; ++i) {
            message.sequence = i;
            for (std::size_t j = 0; j < message.payload.size(); ++j) {
                message.payload[j] = static_cast<std::byte>((i * 31 + j * 13 + (i >> 8)) & 255);
            }
            message.checksum = crc32(message);
            while (true) {
                const auto result = producer.try_push(bytes(message));
                if (result) {
                    break;
                }
                if (stop.stop_requested() || result.status != Status::full) {
                    producer.fail();
                    return;
                }
            }
        }
        producer.close();
    });

    ShmRingConsumer consumer(region);
    Message message{};
    std::uint64_t received = 0;
    for (;;) {
        const auto result = consumer.try_pop(bytes(message));
        if (result.status == Status::empty) {
            continue;
        }
        if (result.status == Status::closed) {
            break;
        }
        CHECK(result && result.count == 1);
        CHECK(message.sequence == received);
        CHECK(message.checksum == crc32(message));
        ++received;
    }
    writer.join();
    CHECK(received == messages && consumer.error_code() == 0);
    std::cout << received << " messages in sequence with valid CRC32\n";
}
} // namespace

int main() {
    return test::run(stress);
}
