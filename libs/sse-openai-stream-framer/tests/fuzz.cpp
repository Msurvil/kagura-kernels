// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <algorithm>
#include <random>

using namespace sse;
using namespace test;

namespace {

struct Outcome {
    Capture capture;
    ParseError error = ParseError::none;
    std::size_t used = 0;
};

Outcome run(std::string_view input, Framing mode, std::size_t cap, std::size_t line,
            std::size_t step) {
    std::array<char, 258> scratch{};
    SseStreamParser parser(std::span<char>(scratch).subspan(1, cap), mode, line);
    Outcome outcome;
    while (outcome.used < input.size()) {
        const auto part = input.substr(outcome.used, step);
        const auto result = parser.feed(part, outcome.capture);
        CHECK(result.consumed <= part.size());
        outcome.used += result.consumed;
        if (!result || parser.http_complete()) break;
        CHECK(result.consumed == part.size());
    }
    outcome.error = parser.finish();
    CHECK(scratch[0] == 0 && scratch[cap + 1] == 0);
    return outcome;
}

} // namespace

int main() {
    const std::string raw = "event: x\r\ndata: one\r\ndata: two\n\n: ignored\ndata: [DONE]\n\n";
    const std::string json = "data: {\"choices\":[{\"delta\":{\"content\":\"🌊\"}}]}\n\n";
    const std::array<std::string, 6> seeds{
        raw, json, "data:\n\nevent:d\ndata:b\nevent:a\ndata:c\n\n",
        chunk(raw) + "0\r\n\r\n", chunk(json.substr(0, 7)) + chunk(json.substr(7)) + "0;end\r\nK: v\r\n\r\n",
        "b;name=\"a\\\"b\"\r\ndata: abc\n\n\r\n0\r\n\r\n"
    };
    std::mt19937 rng(1234567);
    for (int i = 0; i < 20000; ++i) {
        const auto index = rng() % seeds.size();
        const auto mode = index < 3 ? Framing::sse : Framing::http_chunked;
        auto input = seeds[index];
        const auto changes = 1 + rng() % 6;
        for (std::size_t j = 0; j < changes && !input.empty(); ++j) {
            const auto at = rng() % input.size();
            const auto byte = static_cast<char>(rng() & 255U);
            switch (rng() % 7) {
                case 0: input.resize(at); break;
                case 1: input[at] = byte; break;
                case 2: input.erase(at, 1 + rng() % 8); break;
                case 3: input.insert(at, 1, byte); break;
                case 4: input[at] ^= static_cast<char>(1U << (rng() % 8)); break;
                case 5: input.insert(at, 1 + rng() % 80, (rng() & 1U) ? '\n' : '\r'); break;
                default: input.insert(at, input.substr(at, 1 + rng() % 16));
            }
        }
        const std::size_t cap = (rng() & 1U) ? 256 : rng() % 96;
        const std::size_t line = (rng() & 1U) ? 128 : rng() % 64;
        const auto whole = run(input, mode, cap, line, input.size());
        const auto fragmented = run(input, mode, cap, line, (rng() & 1U) ? 1 : 2 + rng() % 15);
        CHECK(whole.error == fragmented.error);
        CHECK(whole.capture.events == fragmented.capture.events);
        if (whole.error == ParseError::none) CHECK(whole.used == fragmented.used);
    }
}
