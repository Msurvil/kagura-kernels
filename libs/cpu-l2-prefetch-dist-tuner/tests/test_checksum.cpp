#include "check.hpp"

#include <vector>

namespace lp = l2prefetch;

int main() {
    std::vector<std::byte> bytes(144 * 1031 + 63);
    tests::fill(bytes);
    for (auto stride : lp::block_strides) {
        for (std::size_t offset = 0; offset < 64; ++offset) {
            const auto data = std::span(bytes).subspan(offset, stride * 1031);
            const auto expected = tests::reference(data);
            tests::every_setting([&](lp::Setting setting) {
                CHECK(lp::stream(data, stride, setting) == expected);
            });
        }
    }
    // Force a carry past 32 bits, including a non-vector-sized last chunk.
    bytes.assign(17 * 1048577, std::byte{255});
    const std::uint64_t expected = 255ULL * bytes.size();
    CHECK(expected > 0xFFFFFFFFULL);
    CHECK(lp::stream(bytes, 17, {lp::Hint::t1, 32}) == expected);
    CHECK(lp::stream(bytes, 17) == expected);
}
