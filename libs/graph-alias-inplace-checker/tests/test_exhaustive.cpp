#include "check.hpp"

#include <array>
#include <span>

namespace test {

// Work backwards from the exports. A def conflicts with the other buffer's
// current operands or a use of its value still live beyond this step.
bool reverse_liveness(unsigned trace, unsigned exports) {
    bool x_live = (exports & 1U) != 0;
    bool y_live = (exports & 2U) != 0;
    for (int shift = 8; shift >= 0; shift -= 4) {
        const unsigned x = (trace >> shift) & 3U;
        const unsigned y = (trace >> (shift + 2)) & 3U;
        if (((x & 2U) && (y || y_live)) || ((y & 2U) && (x || x_live))) {
            return false;
        }
        x_live = (x & 1U) || (x_live && !(x & 2U));
        y_live = (y & 1U) || (y_live && !(y & 2U));
    }
    return !x_live;
}

} // namespace test

int main() {
    using enum ga::Mode;
    constexpr std::array modes{read, write, read_write};
    for (unsigned trace = 0; trace < 4096; ++trace) {
        ga::Graph graph;
        const auto x = graph.add_buffer(1);
        const auto y = graph.add_buffer(1);
        const auto op = graph.add_op({{x, read}, {y, write}}, {{0, 1}});
        for (unsigned shift = 0; shift < 12; shift += 4) {
            std::array<ga::Access, 2> args{};
            std::size_t count = 0;
            const unsigned left = (trace >> shift) & 3U;
            const unsigned right = (trace >> (shift + 2)) & 3U;
            if (left) args[count++] = {x, modes[left - 1]};
            if (right) args[count++] = {y, modes[right - 1]};
            graph.add_op(std::span<const ga::Access>(args).first(count));
        }
        for (unsigned exports = 0; exports < 4; ++exports) {
            auto copy = graph;
            if (exports & 1U) copy.observe(x);
            if (exports & 2U) copy.observe(y);
            const auto actual = ga::Verifier(copy).check(op, {0, 1});
            CHECK(actual.safe() == test::reverse_liveness(trace, exports));
        }
    }
    return 0;
}
