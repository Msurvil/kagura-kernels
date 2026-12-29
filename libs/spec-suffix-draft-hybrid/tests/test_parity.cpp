#include "support.hpp"

#include <array>
#include <random>
#include <string_view>

using namespace checks;

int main() {
    std::mt19937 random(0x7c27bdU);
    SuffixAutomaton sam(2048);
    constexpr std::string_view code = "if (cache[key] == 0) { cache[key] = read(key); }\n";
    constexpr std::array<Token, 7> period{2, 1, 2, 1, 2, 1, 3};
    std::array<Token, 25> query{};

    for (unsigned mode = 0; mode < 6; ++mode) {
        sam.reset();
        for (std::size_t i = 0; i < sam.capacity(); ++i) {
            Token token{};
            switch (mode) {
            case 0: token = static_cast<Token>(random() % 3); break;
            case 1: token = static_cast<Token>(random() % 91); break;
            case 2: token = static_cast<Token>(random()); break;
            case 3: token = period[i % period.size()]; break;
            case 4: token = static_cast<Token>(code[i % code.size()]); break;
            case 5: token = (i % 71 == 0) ? static_cast<Token>(random()) : 0; break;
            }
            sam.extend(token);
            const auto history = sam.history();
            const auto width = (std::min)(history.size(), std::size_t{1} + random() % 64);
            compare(sam, history.last(width), random() % 13);

            // Splice arbitrary prefixes onto real substrings, force suffix
            // link traversal, and include matches away from the live tail.
            const std::size_t end = 1 + random() % history.size();
            const auto copied = (std::min)(end, query.size() - 1);
            query.fill(static_cast<Token>(random()));
            std::ranges::copy(history.first(end).last(copied), std::span(query).last(copied).begin());
            if (i % 4 == 0) {
                query[query.size() - 1 - random() % copied] ^= 1U;
            }
            compare(sam, query, random() % 48);
            if (i % 233 == 0) {
                compare(sam, history, 17);
            }
        }
    }
}
