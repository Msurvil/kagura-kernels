#include "check.hpp"
#include "kvcal/serialization.hpp"
#include "kvcal/calibration.hpp"
#include <array>

namespace test {

void reseal(std::vector<std::uint8_t>& bytes) {
    const auto n = bytes.size() - 4;
    const auto crc = kvcal::crc32c(std::span(bytes).first(n));
    for (unsigned i = 0; i < 4; ++i)
        bytes[n + i] = static_cast<std::uint8_t>(crc >> (8 * i));
}

} // namespace test

int main() {
    using kvcal::Format;
    constexpr std::array<std::uint8_t, 9> digits{'1','2','3','4','5','6','7','8','9'};
    CHECK(kvcal::crc32c(digits) == 0xe3069283u);
    CHECK(kvcal::crc32c({}) == 0);
    for (const auto f : {Format::i8_symmetric, Format::i8_asymmetric, Format::u4_asymmetric,
                         Format::u4_symmetric, Format::e4m3}) {
        const std::array<float, 6> x{0, 3, 2, 0, -7, -1};
        const auto table = kvcal::calibrate({0x01020304, 2, 3, 2, f}, x);
        auto blob = kvcal::serialize(table);
        CHECK(blob.size() == (f == Format::i8_asymmetric || f == Format::u4_asymmetric ? 48 : 44));
        CHECK(blob[0] == 'K' && blob[1] == 'V' && blob[2] == 'S' && blob[3] == '1');
        CHECK(blob[8] == 4 && blob[11] == 1);
        CHECK(kvcal::deserialize(blob) == table);
        CHECK(kvcal::serialize(kvcal::deserialize(blob)) == blob);
        for (std::size_t i = 0; i < blob.size(); ++i) {
            REJECT(kvcal::deserialize(std::span(blob).first(i)));
            blob[i] ^= 1;
            REJECT(kvcal::deserialize(blob));
            blob[i] ^= 1;
        }
        blob.push_back(0);
        REJECT(kvcal::deserialize(blob));
    }
    const kvcal::ScaleTable table{{5, 1, 1, 1, Format::u4_asymmetric}, {{1, 8}}};
    auto bytes = kvcal::serialize(table);
    CHECK(bytes[24] == 0 && bytes[25] == 0 && bytes[26] == 128 && bytes[27] == 63 && bytes[28] == 8);
    bytes[28] = 16;
    test::reseal(bytes);
    REJECT(kvcal::deserialize(bytes));
    bytes[28] = 8;
    bytes[27] = 255;
    test::reseal(bytes);
    REJECT(kvcal::deserialize(bytes));
    bytes = kvcal::serialize(table);
    for (int i = 12; i < 20; ++i) bytes[i] = 255;
    test::reseal(bytes);
    REJECT(kvcal::deserialize(bytes));
    auto invalid = table;
    invalid.scales.clear();
    REJECT(kvcal::serialize(invalid));
}
