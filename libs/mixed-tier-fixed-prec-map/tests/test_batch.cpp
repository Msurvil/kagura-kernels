#include "common.hpp"

int main() {
    using Backend = fpm::BatchBackend;
    for (const auto tiers : {1u, 3u, 4u, 5u, 15u, 16u}) {
        constexpr std::uint32_t layers = 11;
        constexpr std::uint32_t width = 37;
        const auto map = test::make_map(layers, width, tiers);
        std::array<fpm::Expert, 66> keys{};
        std::array<fpm::Tier, 66> output{};
        for (std::size_t n = 8; n <= 64; ++n) {
            auto input = std::span{keys}.subspan(1, n);
            for (std::uint32_t i = 0; i < n; ++i) {
                input[i] = {(i * 3 + 1) % layers, (i * 17 + 4) % width};
            }
            input[0] = {0, 0};
            input[n - 1] = {layers - 1, width - 1};
            for (auto backend : {Backend::scalar, Backend::automatic, Backend::avx2}) {
                output.fill(255);
                const bool ok = map.lookup_batch(input, std::span{output}.subspan(1), backend);
                REQUIRE(ok == (backend != Backend::avx2 || fpm::avx2_available()));
                REQUIRE(output[0] == 255);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto key = input[i];
                    const auto tier = test::reference(key.layer, key.expert_id, tiers);
                    REQUIRE(output[i + 1] == (ok ? tier : 255));
                }
                REQUIRE(output[n + 1] == 255);
            }
        }

        output.fill(89);
        const auto baseline = output;
        for (auto n : {0, 1, 7, 65}) {
            REQUIRE(!map.lookup_batch(std::span{keys}.first(n), output));
        }
        auto input = std::span{keys}.first(64);
        REQUIRE(!map.lookup_batch(input, std::span{output}.first(63)));
        REQUIRE(!map.lookup_batch(input, output, static_cast<Backend>(99)));
        input[63] = {0, width};
        REQUIRE(!map.lookup_batch(input, output));
        input[63] = {layers, 0};
        REQUIRE(!map.lookup_batch(input, output, Backend::scalar));
        input[63] = {0, 0};
        input[0] = {0xffffffffu, 0xffffffffu};
        REQUIRE(!map.lookup_batch(input, output));
        REQUIRE(output == baseline);
    }

    const auto one = test::make_map(1, 1, 1);
    std::array<fpm::Expert, 64> repeated{};
    std::array<fpm::Tier, 64> output{};
    output.fill(255);
    REQUIRE(one.lookup_batch(repeated, output));
    REQUIRE(std::ranges::all_of(output, [](auto tier) { return tier == 0; }));
}
