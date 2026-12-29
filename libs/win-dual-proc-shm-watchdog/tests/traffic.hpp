#pragma once

#include "test.hpp"

#include <algorithm>
#include <array>

namespace test {

inline constexpr std::uint64_t messages = 100000;
using Packet = std::array<std::byte, shmipc::RequestRing::payload_bytes>;

inline Packet packet(std::uint64_t index, unsigned channel) {
    Packet bytes;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>((index * 31 + (index >> 8) + i * 17 + channel) & 255);
    }
    return bytes;
}

inline void transmit(shmipc::Endpoint& endpoint, unsigned channel) {
    for (std::uint64_t index = 0; index < messages; ++index) {
        const auto data = test::packet(index, channel);
        const auto length = index % (data.size() + 1);
        CHECK(endpoint.send(std::span(data).first(length)) == shmipc::Status::Ok);
    }
}

inline void verify(shmipc::Endpoint& endpoint, unsigned channel) {
    Packet buffer{};
    shmipc::MessageInfo info{};
    for (std::uint64_t index = 0; index < messages; ++index) {
        CHECK(endpoint.receive(buffer, info) == shmipc::Status::Ok);
        CHECK(info.sequence == index + 1 && info.size == index % (buffer.size() + 1));
        const auto expected = test::packet(index, channel);
        CHECK(std::equal(buffer.begin(), buffer.begin() + info.size, expected.begin()));
    }
}

} // namespace test
