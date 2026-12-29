#include "common.hpp"

#include <string_view>

namespace {

std::string hex(std::span<const std::uint8_t> bytes) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (const auto byte : bytes) {
        result.push_back(digits[byte / 16]);
        result.push_back(digits[byte % 16]);
    }
    return result;
}

void round_trip(const fpm::FixedPrecisionMap& map) {
    const auto data = map.serialize();
    const auto bits = map.num_layers() * map.num_experts() * map.bits_per_entry();
    REQUIRE(data.size() == 16 + 8 * map.tier_bytes().size() + (bits + 7) / 8 + 36);
    const auto decoded = fpm::FixedPrecisionMap::deserialize(data);
    REQUIRE(decoded.serialize() == data);
    REQUIRE(decoded.fingerprint() == map.fingerprint());
    REQUIRE(decoded.fingerprint_hex() == hex(map.fingerprint()));
    REQUIRE(decoded.to_json() == map.to_json());
    REQUIRE(decoded.to_text() == map.to_text());
}

void fixture(std::uint32_t layers, std::uint32_t experts, std::uint32_t tiers,
             std::string_view expected) {
    const auto map = test::make_map(layers, experts, tiers);
    REQUIRE(map.fingerprint_hex() == expected);
    REQUIRE(map.serialize() == test::make_map(layers, experts, tiers, true).serialize());
    round_trip(map);
}

} // namespace

int main() {
    const auto two_bit = test::example().build();
    REQUIRE(hex(two_bit.serialize()) ==
            "46504d3102030000020000000300000000000000000000000300000000000000f4010000000000006408"
            "2698c323a6d6d4c385d819284e7f596dd4b2a9d20e128441db05b0e4ff9526aec640c502");
    round_trip(two_bit);

    constexpr std::array<std::uint64_t, 5> costs{0, 1, 2, 3, 4};
    fpm::Builder builder(1, 5, costs);
    for (unsigned id = 0; id < 5; ++id) {
        builder.set(0, id, id);
    }
    const auto four_bit = builder.build();
    REQUIRE(hex(four_bit.serialize()) ==
            "46504d3104050000010000000500000000000000000000000100000000000000"
            "020000000000000003000000000000000400000000000000103204"
            "4279ed387076d8920b56dc511a75a94ee387689183b6b91c556e4f982e7ba6e94cf9be42");
    round_trip(four_bit);

    fixture(40, 128, 4, "601026d36c7243132b2e3c5d2b4fa2261b0c0052f5ebf53d3be6de51d04b943d");
    fixture(64, 256, 16, "26b6797217745a5bbb6a2229c980cb616e144d20af1664e12368cbf050c8856d");
    fixture(1, 32, 4, "7805f7df70b5415c7b448184648a24d694836f03690abd533a31cdc77fa43d50");
    fixture(1, 64, 4, "6c35f82f5727f6328918383e5d58fce956a18562d8515a228e15dfee4a26c7da");

    for (unsigned tiers = 1; tiers <= 16; ++tiers) {
        for (unsigned width = 1; width <= 65; ++width) {
            round_trip(test::make_map(3, width, tiers));
        }
    }
    const auto original = fpm::Builder(1, 6, costs).build().fingerprint();
    REQUIRE(original != fpm::Builder(2, 3, costs).build().fingerprint());
    auto changed = costs;
    ++changed.back();
    REQUIRE(original != fpm::Builder(1, 6, changed).build().fingerprint());
}
