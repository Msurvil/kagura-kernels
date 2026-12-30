#pragma once

#include "think_loop/loop_guard.hpp"

#include <array>
#include <string_view>

namespace fixtures {

// Whitespace-delimited pieces keep trailing whitespace, including line endings.
// IDs are assigned by exact spelling so repeated pieces get the same ID.
inline constexpr std::array<std::string_view, 9> structured{
    "for (int i = 0; i < count; ++i) {\n"
    "    output[i] = input[i] * scale + bias;\n"
    "}\n"
    "return output;\n",

    "switch (state) {\n"
    "case Idle: return start();\n"
    "case Reading: return consume();\n"
    "case Done: return finish();\n"
    "default: throw invalid_state();\n"
    "}\n",

    "```cpp\n"
    "counter.advance();\n"
    "counter.advance();\n"
    "counter.advance();\n"
    "if (running) {\n"
    "    if (ready) {\n"
    "        schedule();\n"
    "    }\n"
    "}\n"
    "```\n",

    "| sensor | reading | unit |\n"
    "| :--- | ---: | :---: |\n"
    "| north | 15 | C |\n"
    "| south | 22 | C |\n"
    "| east | 19 | C |\n"
    "| west | 17 | C |\n",

    "key\tprice\tcount\n"
    "pear\t2\t90\n"
    "apple\t3\t20\n"
    "plum\t2\t35\n"
    "cherry\t4\t20\n",

    "| Mon | Tue | Wed | Thu | Fri |\n"
    "| --- | --- | --- | --- | --- |\n"
    "| 0 | 0 | 0 | 0 | 0 |\n"
    "| 4 | 4 | 4 | 4 | 4 |\n",

    "1. Open the input file for reading.\n"
    "2. Read the header and check its size.\n"
    "3. Decode each record in order.\n"
    "4. Close the input file after processing.\n",

    "1) Place the block on shelf A\n"
    "2) Place the block on shelf B\n"
    "3) Place the block on shelf C\n"
    "4) Place the block on shelf D\n",

    "a) Measure the width in meters\n"
    "b) Measure the height in centimeters\n"
    "c) Compute the area in square meters\n"
    "d) Record the result with units\n"
};

inline std::size_t count_hits(think_loop::LoopGuard& guard, std::string_view text) {
    std::array<std::string_view, 128> vocabulary{};
    std::size_t words = 0;
    std::size_t hits = 0;
    constexpr std::string_view spaces = " \n\r\t";
    while (!text.empty()) {
        const auto end = text.find_first_of(spaces);
        const auto next = end == text.npos ? text.npos : text.find_first_not_of(spaces, end);
        const auto piece = text.substr(0, next);
        text.remove_prefix(piece.size());
        std::size_t id = 0;
        while (id < words && vocabulary[id] != piece) {
            ++id;
        }
        if (id == words) {
            vocabulary.at(words++) = piece;
        }
        if (guard.observe_token(static_cast<think_loop::TokenId>(id), piece)) {
            ++hits;
        }
    }
    return hits + static_cast<std::size_t>(static_cast<bool>(guard.finish_text()));
}

} // namespace fixtures
