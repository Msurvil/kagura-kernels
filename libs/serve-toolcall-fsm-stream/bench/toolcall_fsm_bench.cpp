#include <toolcall/parser.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

constexpr std::string_view block =
    "Here is the plan. <think>Check the forecast, then choose a route.</think>\n"
    R"(<tool_call>{"name":"forecast","arguments":{"city":"Paris","days":[1,2,3]}}</tool_call>)"
    "\n```json\n"
    R"({"name":"route","arguments":{"via":["駅","centre"],"note":"\"</tool_call>\"","walk":true}})"
    "\n```\n"
    R"(<tool_call><function=save><parameter=key>journey</parameter></function></tool_call>)"
    "\nChecking the results.\n";

constexpr std::size_t blocks = 1'048'576 / block.size();
constexpr std::size_t repeats = 8;
constexpr std::size_t trials = 5;

struct Counts {
    std::size_t calls = 0;
    std::size_t bytes = 0;
    bool failed = false;

    void operator()(const toolcall::Event& event) {
        if (const auto* part = std::get_if<toolcall::ToolArgDelta>(&event)) {
            bytes += part->json_fragment.size();
        } else if (const auto* end = std::get_if<toolcall::ToolCallEnd>(&event)) {
            ++calls;
            if (!end->complete) failed = true;
        } else if (std::holds_alternative<toolcall::ParseRecoveryWarning>(event)) {
            failed = true;
        }
    }
};

void run(toolcall::Parser& parser, std::string_view input, std::size_t width) {
    parser.reset();
    while (!input.empty()) {
        const auto chunk = input.substr(0, width);
        parser.feed(chunk);
        input.remove_prefix(chunk.size());
    }
    parser.finish();
}

} // namespace

int main() {
    std::string input;
    input.reserve(blocks * block.size());
    for (std::size_t i = 0; i < blocks; ++i) input.append(block);

    Counts counts;
    toolcall::Parser parser(counts);
    run(parser, input, input.size());
    const auto reference = counts;
    if (reference.failed || reference.calls != 3 * blocks || !reference.bytes) return 1;

    std::cout << "Corpus " << input.size() << " bytes, " << reference.calls << " calls, "
              << reference.bytes << " argument bytes, parser " << sizeof(parser) << " bytes\n"
              << "Median of " << trials << " trials of " << repeats << " passes each\n"
              << "chunk (B)      MB/s     ns/feed\n" << std::fixed << std::setprecision(2);

    for (const auto width : {1u, 8u, 64u}) {
        run(parser, input, width);
        std::array<double, trials> times{};
        for (auto& seconds : times) {
            counts = {};
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t n = 0; n < repeats; ++n) run(parser, input, width);
            const auto stop = std::chrono::steady_clock::now();
            seconds = std::chrono::duration<double>(stop - start).count();
            if (counts.failed || counts.calls != repeats * reference.calls ||
                counts.bytes != repeats * reference.bytes) {
                std::cerr << "Parser output differs across runs\n";
                return 1;
            }
        }
        std::sort(times.begin(), times.end());
        const auto seconds = times[trials / 2];
        const auto feeds = repeats * ((input.size() + width - 1) / width);
        const auto mb = static_cast<double>(repeats * input.size()) / 1e6;
        std::cout << std::setw(9) << width << std::setw(10) << mb / seconds
                  << std::setw(12) << seconds * 1e9 / static_cast<double>(feeds) << '\n';
    }
    return 0;
}
