#include "support.hpp"

#include <algorithm>
#include <bit>
#include <tuple>

namespace h2d = prefill_h2d;
using test::p;

namespace test {

using Score = std::tuple<unsigned, unsigned, unsigned>;

// Enumerate actual DMA intervals starting at the next required page. Trimming
// unused leading and trailing pages cannot make a solution worse. Costs are
// in quarter pages, with 1000 acting as a count-first objective on eight pages.
Score reference(unsigned mask, unsigned cap, unsigned limit, unsigned weight) {
    if (mask == 0) {
        return {};
    }
    const unsigned start = static_cast<unsigned>(std::countr_zero(mask));
    unsigned gap = 0;
    Score best{100000, 0, 0};
    for (unsigned length = 1; length <= cap; ++length) {
        const unsigned end = start + length - 1;
        if ((mask & (1U << end)) == 0) {
            if (++gap > limit) {
                break;
            }
            continue;
        }
        gap = 0;
        const unsigned rest = mask & ~((1U << (end + 1)) - 1);
        auto [cost, count, pages] = test::reference(rest, cap, limit, weight);
        best = (std::min)(best, Score{cost + weight + 4 * length, count + 1, pages + length});
    }
    return best;
}

}  // namespace test

int main() {
    test::Buffers<8, 8> buffers;
    for (unsigned mask = 1; mask < 256; ++mask) {
        std::array<h2d::ExpertSlot, 8> slots{};
        std::size_t count = 0;
        for (unsigned page = 0; page < 8; ++page) {
            if ((mask & (1U << page)) != 0) {
                slots[count++] = {page, page * p, p, page * p};
            }
        }
        for (unsigned cap = 1; cap <= 8; ++cap) {
            for (unsigned limit : {0U, 1U, 2U, 7U}) {
                for (unsigned weight : {0U, 3U, 4U, 5U, 7U, 8U, 13U, 1000U}) {
                    h2d::PlanOptions options{limit * p, cap * p};
                    if (weight != 1000) {
                        options.cost_model = h2d::DmaCostModel{static_cast<double>(weight), 1.024};
                    }
                    const auto actual = buffers.run(std::span{slots}.first(count), options);
                    const auto [cost, ops, pages] = test::reference(mask, cap, limit, weight);
                    CHECK(actual && actual.dma_count == ops && actual.dma_bytes == pages * p);
                    CHECK(actual.dma_count * weight + 4 * (actual.dma_bytes / p) == cost);
                    CHECK(actual.dma_bytes == count * p + actual.gap_bytes);
                }
            }
        }
    }
}
