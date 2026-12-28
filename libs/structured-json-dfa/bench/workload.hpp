// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace workload {

struct Case {
    std::string_view name, schema, document;
};

inline constexpr Case weather{
    "weather",
    R"({
      "type":"object","additionalProperties":false,
      "required":["name","arguments"],
      "properties":{
        "name":{"type":"string","enum":["forecast","current"]},
        "arguments":{"type":"object","additionalProperties":false,
          "required":["cities","units","days"],
          "properties":{
            "cities":{"type":"array","minItems":1,"maxItems":3,"items":{
              "type":"object","required":["city"],"additionalProperties":false,
              "properties":{"city":{"type":"string","maxLength":24},
                            "elevation":{"type":"number"}}}},
            "units":{"type":"string","enum":["metric","imperial"]},
            "days":{"type":"integer"},
            "hourly":{"type":"boolean"}
          }}
      }
    })",
    R"({"name":"forecast","arguments":{"cities":[{"city":"Oslo","elevation":2.3e+1},{"city":"Lima"}],"units":"metric","days":3,"hourly":false}})"
};

inline constexpr Case search{
    "search",
    R"({
      "type":"object","required":["tool","args"],"additionalProperties":false,
      "properties":{
        "tool":{"type":"string","enum":["search","suggest"]},
        "args":{"type":"object","required":["query","filters"],
          "properties":{
            "query":{"type":"string","minLength":1},
            "filters":{"type":"array","items":{"type":"object",
              "required":["tag","value"],"properties":{
                "tag":{"type":"string","enum":["author","year","topic"]},
                "value":{"anyOf":[{"type":"integer"},{"type":"null"},{"type":"string"}]}
              }}},
            "offset":{"type":"integer"}
          }}
      }
    })",
    R"({"tool":"search","args":{"query":"lunar cartography","filters":[{"tag":"year","value":2025},{"tag":"topic","value":"craters"}],"offset":0}})"
};

// Byte fallback, JSON fragments, numeric pieces, words and space-prefixed
// words. Sampling with replacement deliberately retains duplicate token IDs.
inline std::vector<std::string> vocabulary(std::size_t size) {
    std::vector<std::string> result;
    result.reserve(size);
    for (unsigned i = 0; i < 256 && result.size() < size; ++i)
        result.emplace_back(1, static_cast<char>(i));
    std::mt19937 rng(0x5eed);
    constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyz";
    constexpr std::string_view numeric = "0123456789";
    constexpr std::array<std::string_view, 12> prefixes{
        "co", "re", "st", "un", "int", "in", "con", "pro", "de", "sh", "ma", "te"};
    while (result.size() < size) {
        const auto kind = rng() % 16;
        std::string token;
        if (kind < 2) {
            const auto sample = kind == 0 ? weather.document : search.document;
            const auto offset = rng() % sample.size();
            token = sample.substr(offset, 2 + rng() % 10);
        } else if (kind == 2) {
            const auto count = 2 + rng() % 5;
            for (std::size_t i = 0; i < count; ++i) token += numeric[rng() % 10];
        } else {
            if (kind % 3 == 0) token += ' ';
            if (kind % 2 == 0) token += prefixes[rng() % prefixes.size()];
            const auto count = 2 + rng() % 6;
            for (std::size_t i = 0; i < count; ++i) token += letters[rng() % letters.size()];
        }
        result.push_back(std::move(token));
    }
    return result;
}

} // namespace workload
