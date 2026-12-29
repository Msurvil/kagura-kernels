#include "test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <random>
#include <vector>

using shmipc::Status;

int main() {
    shmipc::SpscRing<16, 64> ring;
    std::deque<std::vector<std::byte>> model;
    std::uint64_t consumed = 0;
    std::mt19937 rng(0x5457494e);
    shmipc::MessageInfo info{};
    std::array<std::byte, 67> bytes{};
    for (int step = 0; step < 100000; ++step) {
        const bool push = rng() % 5 < 2;
        // Include guaranteed-fit reads so long records cannot dominate the retries.
        const auto size = (!push && rng() % 2 == 0) ? bytes.size() : rng() % bytes.size();
        auto data = std::span(bytes).first(size);
        if (push) {
            for (auto& b : data) {
                b = static_cast<std::byte>(rng() & 255U);
            }
            const auto expected = size > ring.payload_bytes ? Status::PayloadTooLarge
                : model.size() == ring.capacity ? Status::Full : Status::Ok;
            CHECK(ring.try_push(data) == expected);
            if (expected == Status::Ok) {
                model.emplace_back(data.begin(), data.end());
            }
        } else {
            const auto expected = model.empty() ? Status::Empty
                : size < model.front().size() ? Status::BufferTooSmall : Status::Ok;
            CHECK(ring.try_pop(data, info) == expected);
            if (!model.empty()) {
                CHECK(info.sequence == consumed + 1);
                CHECK(info.size == model.front().size());
            }
            if (expected == Status::Ok) {
                CHECK(std::equal(model.front().begin(), model.front().end(), data.begin()));
                model.pop_front();
                ++consumed;
            }
        }
    }
    CHECK(consumed > 20000);

    // Check that the transport preserves floating-point object representations.
    using Bits = std::array<std::uint64_t, 6>;
    constexpr Bits patterns{
        0, 1, 0x8000000000000000ULL, 0x7ff0000000000000ULL,
        0x7ff800000000f00dULL, 0xbff0000000000000ULL
    };
    constexpr auto numbers = std::bit_cast<std::array<double, 6>>(patterns);
    std::array<double, 6> copy{};
    shmipc::SpscRing<2, 64> numeric;
    CHECK(numeric.try_push(std::as_bytes(std::span(numbers))) == Status::Ok);
    CHECK(numeric.try_pop(std::as_writable_bytes(std::span(copy)), info) == Status::Ok);
    CHECK(std::bit_cast<Bits>(copy) == patterns);
}
