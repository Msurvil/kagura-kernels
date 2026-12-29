// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>

namespace iq2s {

// Byte j of a word (shift by 8*j) gives the magnitude for weight j.
// Interpret the 8 magnitudes as ternary digits (8, 25, 43). The standard
// grid lists a subset of the even ranks in increasing order. Bit i selects
// rank 2*i. This representation preserves the exact order, including gaps.
// See NOTICE for the origin of the format constants.
alignas(64) inline constexpr auto iq2s_grid = [] {
    constexpr std::uint64_t selected[] = {
        0xfbcdff537fbfdfffULL, 0xfc45502fc4de6736ULL, 0xe6ff6ffcdbe7fffbULL, 0x5f7804c26d02f84dULL,
        0x0884da2f38114dffULL, 0xbddfe08000434610ULL, 0xc06f37fbffe6d77fULL, 0x6ff6fbc026032996ULL,
        0x36804c26f37f84deULL, 0x184de2df80040261ULL, 0x4024200404c26f00ULL, 0x051239d7de000020ULL,
        0x12d04402613389ceULL, 0x6804c26f36fa0300ULL, 0x0202013000502613ULL, 0x027008004c065000ULL,
        0x1820008200400000ULL, 0xf3fbcda67ffbffc0ULL, 0x800c26d27984de6fULL, 0x4de6ff09bcdfefffULL,
        0xf6400804c26f009cULL, 0x100984de01209bcdULL, 0x7fbc000000804c08ULL, 0x04c26f37f80de6ffULL,
        0xde6ff00060261368ULL, 0x6000804c26f00984ULL, 0x08984de000000502ULL, 0x404000000804c001ULL,
        0x4826d37ba0080000ULL, 0x2012040402613780ULL, 0x000804c26d100010ULL, 0x0000020204044026ULL,
        0x04100400004c0400ULL, 0x0002000000000080ULL, 0x6fb01945e65b7880ULL, 0x00004c07580980deULL,
        0x984de01309bc5fe0ULL, 0x4000000c04c01100ULL, 0x8010018800013019ULL, 0xfb10083002000000ULL,
        0x0044c06500984de4ULL, 0x84de800000402600ULL, 0x500000804c081009ULL, 0x0140980004040004ULL,
        0x00000050000c0000ULL, 0x004e455008000000ULL, 0x8240002004001200ULL, 0x10000804d01a0006ULL,
        0x0000000000004048ULL, 0x1000000808000002ULL, 0x0016180020080000ULL, 0x0000000000010040ULL,
    };
    constexpr unsigned levels[] = {8, 25, 43};
    std::array<std::uint64_t, 1024> grid{};
    unsigned pos = 0;
    for (unsigned rank = 0; rank <= 6560; rank += 2) {
        if ((selected[rank / 128] >> (rank / 2 % 64)) & 1U) {
            std::uint64_t word = 0;
            unsigned digits = rank;
            for (unsigned j = 0; j < 8; ++j, digits /= 3) {
                word |= std::uint64_t{levels[digits % 3]} << (8 * j);
            }
            grid[pos++] = word;
        }
    }
    return grid;
}();

static_assert(iq2s_grid.size() == 1024 && iq2s_grid.back() == 0x2b2b2b2b2b2b2b2bULL);

} // namespace iq2s
