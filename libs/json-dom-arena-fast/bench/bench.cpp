// SPDX-License-Identifier: MIT
#include "json_dom_arena_fast/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using namespace json_arena;
using namespace std::string_view_literals;

// Synthetic travel-planning conversation. Each exchange includes a tool call,
// an escaped JSON response and an assistant summary.
std::string payload(std::size_t bytes) {
    std::string text =
        R"({"model":"travel-assistant","temperature":0.25,"stream":false,"tools":[)"
        R"({"type":"function","function":{"name":"forecast","description":"Get the weather forecast.",)"
        R"("parameters":{"type":"object","properties":{"city":{"type":"string"}},)"
        R"("required":["city"]}}}],"messages":[)"
        R"({"role":"system","content":"Help plan a short trip. Use the weather tool before suggesting any outdoor activities."})";
    constexpr auto question = R"(,{"role":"user","content":")"sv;
    constexpr auto end = R"("}]})"sv;
    constexpr auto notes =
        "Please update my itinerary using the latest weather forecast. "
        "Allow time for a train transfer, suggest an indoor alternative for rainy afternoons, "
        "and reserve a morning for a walk along the river. "sv;
    std::size_t turn = 0;
    for (;;) {
        const std::string id = "forecast_" + std::to_string(++turn);
        const std::string exchange =
            R"(,{"role":"user","content":"What is the weather in Oslo?"},)"
            R"({"role":"assistant","content":null,"tool_calls":[{"id":")" + id +
            R"(","type":"function","function":{"name":"forecast","arguments":"{\"city\":\"Oslo\"}"}}]},)"
            R"({"role":"tool","tool_call_id":")" + id +
            R"(","content":"{\"city\":\"Oslo\",\"high\":18,\"rain\":0.15,\"wind\":[5,8,9]}"},)"
            R"({"role":"assistant","content":"Expect a high of 18 °C and a small chance of rain.\n)"
            R"(The morning should be a good time to walk along the waterfront. Bring a light jacket for the evening."})";
        if (text.size() + exchange.size() + question.size() + end.size() > bytes) break;
        text += exchange;
    }
    text += question;
    if (text.size() + end.size() > bytes) std::abort();
    while (text.size() < bytes - end.size())
        text.append(notes.substr(0, bytes - end.size() - text.size()));
    text += end;
    return text;
}

template<class Operation>
void measure(std::string_view label, std::size_t bytes, Operation operation) {
    constexpr std::size_t work = 16 * 1024 * 1024;
    const auto iterations = work / bytes;
    std::array<double, 7> times{};
    std::size_t checksum = operation();
    for (auto& us : times) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < iterations; ++i) checksum += operation();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        us = std::chrono::duration<double, std::micro>(elapsed).count()
           / static_cast<double>(iterations);
    }
    if (checksum == 0) std::abort();
    std::sort(times.begin(), times.end());
    const double us = times[times.size() / 2];
    std::cout << std::setw(6) << bytes / 1024 << std::setw(16) << label
              << std::fixed << std::setprecision(1) << std::setw(12)
              << static_cast<double>(bytes) / us << std::setprecision(3)
              << std::setw(12) << us << '\n';
}
} // namespace

int main() {
    std::cout << "   KiB       operation        MB/s       us/op\n";
    for (const std::size_t kib : {1u, 32u, 512u}) {
        const auto input = payload(kib * 1024);
        JsonTape tape;
        if (tape.parse(input) || tape.dump() != input) {
            std::cerr << "Payload failed compact round trip\n";
            return 1;
        }
        for (const auto backend : {Backend::Scalar, Backend::AVX2}) {
            if (resolve_backend(backend) != backend) continue;
            measure(backend == Backend::Scalar ? "parse Scalar" : "parse AVX2", input.size(), [&] {
                if (tape.parse(input, {128, backend})) std::abort();
                return tape.nodes().size();
            });
        }
        std::string out;
        measure("dump", input.size(), [&] {
            tape.dump(out);
            return out.size();
        });
        if (out != input) return 1;
    }
}
