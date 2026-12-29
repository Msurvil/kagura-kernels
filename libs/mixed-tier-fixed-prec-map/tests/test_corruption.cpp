#include "common.hpp"
#include "../src/internal.hpp"

namespace {

using Buffer = std::vector<std::uint8_t>;
using Map = fpm::FixedPrecisionMap;

// Repair both checksums to exercise validation independently of damage detection.
void reseal(Buffer& file, bool update_digest = true) {
    auto bytes = std::span{file};
    if (update_digest) {
        const auto digest = fpm::detail::sha256(bytes.first(bytes.size() - 36));
        std::ranges::copy(digest, bytes.last(36).begin());
    }
    const auto crc = fpm::detail::crc32c(bytes.first(bytes.size() - 4));
    for (unsigned i = 0; i < 4; ++i) {
        bytes.last(4)[i] = static_cast<std::uint8_t>(crc >> (8 * i));
    }
}

void reject(std::span<const std::uint8_t> file) {
    REQUIRE_THROWS(std::invalid_argument, Map::deserialize(file));
}

} // namespace

int main() {
    const std::array<std::uint8_t, 9> digits{'1','2','3','4','5','6','7','8','9'};
    REQUIRE(fpm::detail::crc32c(digits) == 0xe3069283u);
    REQUIRE(fpm::detail::crc32c({}) == 0u);
    const auto original = test::example().build().serialize();
    for (std::size_t i = 0; i < original.size(); ++i) {
        reject(std::span{original}.first(i));
        for (unsigned bit = 0; bit < 8; ++bit) {
            auto damaged = original;
            damaged[i] ^= static_cast<std::uint8_t>(1u << bit);
            reject(damaged);
        }
    }
    auto extra = original;
    extra.push_back(0);
    reseal(extra);
    reject(extra);

    auto damaged = original;
    damaged[40] ^= 1;
    reseal(damaged, false);
    reject(damaged);
    reseal(damaged);
    REQUIRE(Map::deserialize(damaged).lookup(0, 0) == 1);

    auto malformed = [&](std::size_t pos, std::uint8_t value) {
        auto file = original;
        file[pos] = value;
        reseal(file);
        reject(file);
    };
    malformed(3, '2');
    malformed(4, 4);
    malformed(5, 0);
    malformed(5, 17);
    malformed(6, 1);
    malformed(7, 1);
    malformed(8, 0);
    malformed(12, 0);
    malformed(12, 255);
    malformed(11, 255);
    malformed(40, 0x67); // tier 3 is undefined
    malformed(41, 0x18); // nonzero unused bits

    auto overflow = original;
    std::fill_n(overflow.begin() + 16, 8, 255);
    reseal(overflow);
    REQUIRE_THROWS(std::length_error, Map::deserialize(overflow));

    auto file = test::make_map(1, 3, 5).serialize();
    file[57] |= 0xf0;
    reseal(file);
    reject(file);
    file[57] = 0x0f;
    reseal(file);
    reject(file);
}
