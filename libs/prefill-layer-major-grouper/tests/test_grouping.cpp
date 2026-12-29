#include "support.hpp"

#include <random>

int main() {
    test::Fixture example({3, 8, 2});
    example.ids = {4, 1, 0, 4, 1, 1};
    example.weights = {0.5f, -0.0f, 0.25f, 0.75f, 0.125f, 0.875f};
    const auto b = example.run();
    test::verify_group(example, b);
    CHECK((example.offsets == std::vector<std::uint32_t>{0, 1, 4, 4, 4, 6, 6, 6, 6}));
    CHECK((example.tokens == std::vector<std::uint16_t>{1, 0, 2, 2, 0, 1}));
    CHECK((example.ranks == std::vector<std::uint8_t>{0, 1, 0, 1, 0, 1}));

    std::mt19937 rng(107);
    for (unsigned trial = 0; trial < 75; ++trial) {
        const auto experts = static_cast<std::uint32_t>(8 + rng() % 249);
        test::Fixture f({static_cast<std::uint32_t>(rng() % 513), experts,
                         static_cast<std::uint32_t>(1 + rng() % experts)});
        for (std::size_t i = 0; i < f.ids.size(); ++i) {
            f.ids[i] = static_cast<std::uint16_t>(rng() % experts);
            f.weights[i] = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
        }
        const auto first = f.run();
        test::verify_group(f, first);
        auto again = f;
        const auto second = again.run();
        test::verify_group(again, second);
        CHECK(f.offsets == again.offsets && f.active == again.active);
        CHECK(f.tokens == again.tokens && f.ranks == again.ranks);
    }
}
