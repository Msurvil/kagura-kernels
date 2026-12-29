#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <cstdint>
#include <limits>
#include <random>

using namespace direct_io;

// Independent reference: enumerate the first and last sector numbers touched
// by the inclusive byte endpoints, without rounding up an exclusive endpoint.
void compare(std::uint64_t offset, std::uint64_t length, std::uint64_t sector) {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const auto plan = DirectSlicePlanner::plan(offset, length, sector);
    const auto first = offset / sector;
    if (length == 0) {
        CHECK(plan && plan.aligned_offset == first * sector && plan.aligned_length == 0);
        CHECK(plan.head_pad == 0 && plan.tail_pad == 0 && plan.payload_len == 0);
        return;
    }
    if (length - 1 > max - offset) {
        CHECK(plan.error == SliceError::overflow);
        return;
    }
    const auto final_byte = offset + (length - 1);
    const auto last = final_byte / sector;
    if (last == max / sector) {
        CHECK(plan.error == SliceError::overflow);
        return;
    }
    CHECK(plan && plan.aligned_offset == first * sector);
    CHECK(plan.aligned_length == (last - first + 1) * sector);
    CHECK(plan.payload_len == length && plan.head_pad == offset % sector);
    CHECK(plan.tail_pad == sector - 1 - final_byte % sector);
}

int main() {
    std::mt19937_64 random(0x2a61c);
    for (std::uint64_t sector : {512u, 4096u}) {
        for (std::uint64_t head = 0; head < sector; ++head) {
            const auto remaining = sector - head;
            for (auto length : {remaining - 1, remaining, remaining + 1, sector, 2 * sector + head}) {
                compare(7 * sector + head, length, sector);
            }
        }
        for (int i = 0; i < 100000; ++i) {
            const auto offset = random();
            const auto length = random();
            compare(offset, length, sector);
            compare(offset, length % (2u << 20), sector);
            compare(std::numeric_limits<std::uint64_t>::max() - offset % (4 * sector),
                    length % (3 * sector), sector);
        }
    }
}
