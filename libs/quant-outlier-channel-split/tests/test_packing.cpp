#include "check.hpp"
#include "ocs/formats.hpp"
#include "ocs/split.hpp"

#include <algorithm>
#include <array>

int main() {
    const ocs::Channels map(7, std::array{6u, 1u});
    constexpr std::array matrix{-8.f, 1.03125f, -1.f, 0.f, 7.f, -4.f, -0.f,
                                  0.f, -2.f,      0.f, 0.f, 0.f,  0.f,  3.f};
    const auto q4 = ocs::repack({matrix, 2, 7}, map);
    CHECK(q4.rows() == 2 && q4.blocks_per_row() == 1 && q4.bytes_per_row() == 3);
    CHECK(std::ranges::equal(q4.codes(), std::array{0x70, 0xf8, 0x04, 0, 0, 0}));
    CHECK(std::ranges::equal(q4.scales(), std::array{1.f, 0.f}));
    CHECK(std::ranges::equal(q4.outliers(), std::array{0x3c20, 0x8000, 0xc000, 0x4200}));
    CHECK(q4.payload_bytes() == 22 && q4.storage_bytes() == 50);
    std::array<float, 14> dense{};
    ocs::unpack(q4, dense);
    CHECK(dense == matrix && std::signbit(dense[6]));

    constexpr std::array second{-2.f, 1.001f, -1.f, 0.f, 1.f, -0.5f, -42.f};
    const auto q2 = ocs::repack({second, 1, 7}, map, {ocs::OutlierFormat::bf16, ocs::BulkFormat::q2});
    CHECK(q2.bytes_per_row() == 2 && q2.outliers()[0] == ocs::to_bf16(1.001f));
    CHECK(std::ranges::equal(q2.codes(), std::array{0xe4, 0x01}));
    CHECK(q2.scales()[0] == 1);
    CHECK(q2.payload_bytes() == 10 && q2.storage_bytes() == 38);
    std::array<float, 7> result{};
    ocs::unpack(q2, result);
    CHECK((result == std::array{-2.f, 1.f, -1.f, 0.f, 1.f, -1.f, -42.f}));

    // Removing the first column shifts both quantization boundaries.
    std::array<float, 66> wide{};
    wide[0] = 65400;
    wide[32] = 7;
    wide[33] = -16;
    wide[65] = 21;
    const auto three = ocs::repack({wide, 1, wide.size()}, ocs::Channels(66, std::array{0u}));
    CHECK(std::ranges::equal(three.scales(), std::array{1.f, 2.f, 3.f}));
    CHECK(three.codes().size() == 33 && three.codes().back() == 15);
    ocs::unpack(three, wide);
    CHECK(wide[0] == ocs::from_fp16(ocs::to_fp16(65400.f)));
    CHECK(wide[32] == 7 && wide[33] == -16 && wide[65] == 21);
}
