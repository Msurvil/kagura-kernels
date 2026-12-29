// SPDX-License-Identifier: MIT
#include <toolcall_stream_parser/parser.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace toolcall;
using Clock = std::chrono::steady_clock;

constexpr std::string_view sample =
    "The first step is to check both sources. This is a <third> ordinary tag.\n"
    "<think>Look at the station readings, then check a second sensor. "
    "The substring </thi is just text. Keep track of the sampling window.</think>\n"
    R"(<tool_call>{"name":"read","arguments":{"site":"coast","ids":[14,17,20],)"
    R"("options":{"filter":"ignore </tool_call> here","limit":1.5e2}}}</tool_call>)"
    "\nI will check the other sensor now.\n"
    "<tool_call><function=compare><parameter=source>inland</parameter>"
    "<parameter=window>3h</parameter></function></tool_call>\n"
    "Both readings are available.\n";
constexpr std::size_t repetitions = 16384;

struct Counts {
    std::size_t bytes = 0, calls = 0;
    void operator()(const Event& event) {
        std::visit([this](auto e) {
            using T = decltype(e);
            if constexpr (std::is_same_v<T, ToolCallEnd>) ++calls;
            else if constexpr (std::is_same_v<T, ParseWarning>) throw std::runtime_error("invalid input");
            else if constexpr (std::is_same_v<T, ToolCallArgsDelta>) bytes += e.json_fragment.size();
            else if constexpr (std::is_same_v<T, ToolCallBegin>) bytes += e.name.size();
            else bytes += e.text.size();
        }, event);
    }
};

template<std::size_t N>
void measure(std::string_view label, std::string_view stream, std::array<std::size_t, N> widths) {
    std::array<double, 5> timings{};
    std::size_t tokens = 0;
    Counts counts;
    for (std::size_t round = 0; round <= timings.size(); ++round) {
        counts = {};
        tokens = 0;
        Parser parser(std::ref(counts));
        auto input = stream;
        const auto start = Clock::now();
        while (!input.empty()) {
            const auto size = std::min(widths[tokens % N], input.size());
            parser.feed(input.substr(0, size));
            input.remove_prefix(size);
            ++tokens;
        }
        parser.finish();
        const auto elapsed = Clock::now() - start;
        if (counts.calls != 2 * repetitions || !counts.bytes)
            throw std::runtime_error("unexpected parser output");
        if (round) timings[round - 1] = std::chrono::duration<double>(elapsed).count();
    }
    std::sort(timings.begin(), timings.end());
    const auto seconds = timings[timings.size() / 2];
    std::cout << label << "  " << std::fixed << std::setprecision(2)
              << static_cast<double>(stream.size()) / seconds / 1e6 << " MB/s  "
              << 1e9 * seconds / static_cast<double>(tokens) << " ns/token  "
              << tokens << " tokens  " << counts.bytes << " output bytes\n";
}

} // namespace

int main() {
    std::string stream;
    stream.reserve(sample.size() * repetitions);
    for (std::size_t i = 0; i < repetitions; ++i) stream += sample;
    std::cout << stream.size() << " input bytes, " << 2 * repetitions
              << " calls, median of 5 after warmup\n";
    measure("1 byte     ", stream, std::array<std::size_t, 1>{1});
    measure("varied 1-8 ", stream, std::array<std::size_t, 8>{1, 4, 3, 5, 2, 8, 4, 5});
    measure("32 bytes   ", stream, std::array<std::size_t, 1>{32});
}
