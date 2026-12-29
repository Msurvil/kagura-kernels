#include "support.hpp"
#include "kvwal/hash.hpp"

#include <bit>

using namespace test;

int main() {
    Bytes data(262145);
    for (std::size_t i = 1; i < data.size(); ++i)
        data[i] = static_cast<std::byte>(((i - 1) * 37 + 11) % 256);
    auto input = std::span{data}.subspan(1);
    struct Vector { std::size_t size; std::uint64_t hash; };
    constexpr Vector vectors[] = {
        {0, 0xc92cc2a1ffabdef0ULL}, {1, 0x885d39ea8b096507ULL},
        {31, 0x8de5e9d6b4a76021ULL}, {32, 0xc58df3a5b52367f7ULL},
        {33, 0x46f07f8071f7ab67ULL}, {4096, 0x60919a46d8940a32ULL},
        {16384, 0x3ce54d1ba5c7043fULL}, {262144, 0xa1e2651884afcc4aULL}
    };
    for (auto [size, expected] : vectors) {
        auto bytes = input.first(size);
        CHECK(hash64(bytes) == expected);
        CHECK(hash64(bytes, HashMode::scalar) == expected);
        for (auto step : {1U, 7U, 31U, 32U, 33U, 1051U}) {
            Hash64 h;
            for (std::size_t i = 0; i < size; i += step) {
                h.update({});
                h.update(bytes.subspan(i, std::min<std::size_t>(step, size - i)));
            }
            CHECK(h.digest() == expected);
            CHECK(h.digest() == expected);
        }
    }
    for (std::size_t n = 0; n < 130; ++n) {
        const auto expected = hash64(input.first(n), HashMode::scalar);
        for (std::size_t i = 0; i <= n; ++i) {
            Hash64 h;
            h.update(input.first(i));
            CHECK(h.digest() == hash64(input.first(i)));
            h.update(input.subspan(i, n - i));
            CHECK(h.digest() == expected);
        }
    }
    auto sample = input.first(512);
    const auto initial = hash64(sample);
    unsigned changed = 0;
    for (auto& b : sample) {
        for (int i = 0; i < 8; ++i) {
            b ^= static_cast<std::byte>(1U << i);
            const auto result = hash64(sample);
            CHECK(result != initial);
            changed += std::popcount(result ^ initial);
            b ^= static_cast<std::byte>(1U << i);
        }
    }
    CHECK(changed > 30 * 4096 && changed < 34 * 4096);
}
