#include "support.hpp"

#include <array>

using namespace checks;

int main() {
    SuffixAutomaton sam(9);
    std::array<Token, 7> query{};
    for (unsigned n = 0; n <= sam.capacity(); ++n) {
        for (unsigned bits = 0; bits < (1U << n); ++bits) {
            sam.reset();
            for (unsigned i = 0; i < n; ++i) {
                sam.extend((bits >> i) & 1U);
            }
            for (unsigned m = 0; m <= query.size(); ++m) {
                for (unsigned pattern = 0; pattern < (1U << m); ++pattern) {
                    for (unsigned i = 0; i < m; ++i) {
                        query[i] = (pattern >> i) & 1U;
                    }
                    const auto view = std::span(query).first(m);
                    compare(sam, view, (bits + pattern) % 5);
                    compare(sam, view, sam.capacity());
                }
            }
        }
    }
}
