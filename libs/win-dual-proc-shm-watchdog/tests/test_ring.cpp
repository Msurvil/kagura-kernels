#include "test.hpp"

#include <array>
#include <limits>
#include <type_traits>

using shmipc::Status;

int main() {
    static_assert(alignof(shmipc::RequestRing) == shmipc::cache_line);
    static_assert(!std::is_copy_constructible_v<shmipc::ResponseRing>);
    shmipc::SpscRing<1, 8> single;
    shmipc::MessageInfo info{};
    std::array<std::byte, 9> input{};
    input.fill(std::byte{0xab});
    std::array<std::byte, 8> output{};
    CHECK(single.try_pop(output, info) == Status::Empty);
    CHECK(single.try_push(input) == Status::PayloadTooLarge);
    CHECK(single.try_push({}) == Status::Ok);
    CHECK(single.try_push({}) == Status::Full);
    CHECK(single.try_pop({}, info) == Status::Ok);
    CHECK(info.size == 0 && info.sequence == 1);
    CHECK(single.try_push(std::span(input).first<8>()) == Status::Ok);
    CHECK(single.try_pop(std::span(output).first<7>(), info) == Status::BufferTooSmall);
    CHECK(info.size == 8 && info.sequence == 2);
    CHECK(single.try_push({}) == Status::Full);
    CHECK(output.back() == std::byte{} && output.front() == std::byte{});
    CHECK(single.try_pop(output, info) == Status::Ok);
    CHECK(info.sequence == 2 && info.size == 8);
    for (auto b : output) {
        CHECK(b == input[0]);
    }

    constexpr auto start = std::numeric_limits<std::uint64_t>::max() - 2;
    shmipc::SpscRing<4, 1> wrap(start);
    for (unsigned round = 0; round < 1000; ++round) {
        for (unsigned i = 0; i < wrap.capacity; ++i) {
            const std::byte value{static_cast<unsigned char>(i)};
            CHECK(wrap.try_push({&value, 1}) == Status::Ok);
        }
        CHECK(wrap.try_push({}) == Status::Full);
        for (unsigned i = 0; i < wrap.capacity; ++i) {
            CHECK(wrap.try_pop(output, info) == Status::Ok);
            CHECK(info.sequence == start + round * wrap.capacity + i + 1);
            CHECK(info.size == 1 && output.front() == static_cast<std::byte>(i));
        }
        CHECK(wrap.try_pop(output, info) == Status::Empty);
    }
}
