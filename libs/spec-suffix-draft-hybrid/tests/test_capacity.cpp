#include "support.hpp"

#include <array>
#include <limits>
#include <stdexcept>

using namespace checks;

int main() {
    expect_throw<std::invalid_argument>([] { SuffixAutomaton invalid(0); });
    expect_throw<std::invalid_argument>([] { SuffixAutomaton invalid(SuffixAutomaton::max_capacity + 1); });
    expect_throw<std::invalid_argument>([] {
        SuffixAutomaton invalid((std::numeric_limits<std::size_t>::max)());
    });

    for (std::size_t cap : {1U, 2U, 3U, 4U, 7U, 15U, 16U, 17U, 31U, 137U, 511U}) {
        SuffixAutomaton sam(cap);
        const auto bytes = sam.storage_bytes();
        const auto* data = sam.history().data();
        CHECK(sam.capacity() == cap);
        CHECK(bytes <= cap * 200 + 600);
        for (std::size_t i = 0; i < 32 * cap; ++i) {
            const Token token = static_cast<Token>((i / cap + i % 5) % 9);
            sam.extend(token);
            CHECK(sam.history().size() == i % cap + 1);
            CHECK(sam.history().data() == data);
            CHECK(sam.history().back() == token);
            CHECK(sam.state_count() <= 2 * sam.history().size());
            CHECK(sam.storage_bytes() == bytes);
            if (i % cap == 0) {
                CHECK(sam.state_count() == 1);
                CHECK(sam.query(sam.history(), cap).frequency == 0);
            }
            if (i % 19 == 0) {
                compare(sam, sam.history(), 4);
            }
        }
        sam.reset();
        CHECK(sam.history().empty());
        CHECK(sam.state_count() == 1);
        CHECK(sam.storage_bytes() == bytes);
    }

    // Exercise near-maximal SAM state and transition counts at scale.
    constexpr std::size_t cap = 65536;
    SuffixAutomaton sam(cap);
    for (std::size_t i = 0; i < cap; ++i) {
        sam.extend(i == 0 ? 1U : 2U);
    }
    CHECK(sam.state_count() == 2 * (cap - 1) - 1);
    CHECK(sam.query(sam.history().last(32), 8).frequency == cap - 33);
    sam.reset();
    sam.extend(0);
    for (std::size_t i = 0; i < cap - 3; ++i) {
        sam.extend(1);
    }
    sam.extend(2);
    sam.extend(3);
    compare(sam, sam.history().last(20), 16);
    compare(sam, std::array<Token, 2>{1, 2}, 16);

    // A large alphabet and all 32 distinguishing bits in one trie.
    sam.reset();
    sam.extend(0);
    for (unsigned bit = 0; bit < 32; ++bit) {
        sam.extend(1U << bit);
    }
    for (std::size_t i = 33; i < cap; ++i) {
        sam.extend(static_cast<Token>(i) * 2654435761U);
    }
    for (unsigned bit = 0; bit < 32; ++bit) {
        compare(sam, std::array<Token, 1>{1U << bit}, 5);
    }
    CHECK(sam.query(sam.history(), cap).match_len == 0);
}
