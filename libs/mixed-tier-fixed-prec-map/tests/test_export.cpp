#include "common.hpp"

#include <locale>

namespace {

struct Grouped final : std::numpunct<char> {
    char do_thousands_sep() const override { return '_'; }
    std::string do_grouping() const override { return "\1"; }
};

} // namespace

int main() {
    const auto map = test::example().build();
    const auto saved = std::locale::global(std::locale(std::locale::classic(), new Grouped));
    constexpr auto json = "{\"num_layers\":2,\"num_experts\":3,\"num_tiers\":3,"
                          "\"tier_bytes\":[0,3,500],\"tiers\":[[0,1,2],[1,0,2]]}";
    constexpr auto text = "FPM1 2 3 3\ntier_bytes 0 3 500\nlayer 0 0 1 2\nlayer 1 1 0 2\n";
    REQUIRE(map.to_json() == json);
    REQUIRE(map.to_text() == text);
    REQUIRE(map.fingerprint_hex() == "2698c323a6d6d4c385d819284e7f596dd4b2a9d20e128441db05b0e4ff9526ae");

    std::array<std::uint64_t, 16> costs{};
    costs[15] = std::numeric_limits<std::uint64_t>::max();
    const auto high = fpm::Builder(1, 1, costs).set(0, 0, 15).build();
    REQUIRE(high.to_json().ends_with("18446744073709551615],\"tiers\":[[15]]}"));
    REQUIRE(high.to_text().ends_with("18446744073709551615\nlayer 0 15\n"));
    std::locale::global(saved);
    REQUIRE(map.to_json() == json);
    REQUIRE(map.to_text() == text);
}
