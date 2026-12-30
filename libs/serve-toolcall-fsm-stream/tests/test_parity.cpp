#include "support.hpp"

#include <random>

int main() {
    constexpr std::size_t size = 100 * 1024;
    const std::string args = R"({"body":"🧩 \\\" } </tool_call> ```","more":[0.5e-8,true,{}]})";
    const std::string block = "☕<think>計画</think><tool_call>{\"name\":\"read\",\"arguments\":" +
                              args + "}</tool_call>\n```json\n{\"name\":\"write\"}\n```"
                              "<tool_call><function=put><parameter=x>é</parameter></function></tool_call>";
    std::string input;
    test::Trace expected;
    toolcall::CallId id = 0;
    while (input.size() + block.size() <= size) {
        input += block;
        expected.insert(expected.end(), {
            test::text("☕"), test::thought("計画"), test::start(id + 1, "read"),
            test::args(id + 1, args), test::end(id + 1), test::text("\n"),
            test::start(id + 2, "write"), test::args(id + 2, "{}"), test::end(id + 2),
            test::start(id + 3, "put"), test::args(id + 3, R"({"x":"é"})"), test::end(id + 3)
        });
        id += 3;
    }
    if (input.size() < size) expected.push_back(test::text(std::string(size - input.size(), '!')));
    input.resize(size, '!');
    test::expect(test::parse(input), expected);
    for (auto width : {1u, 3u, 8u, 64u}) test::expect(test::parse(input, width), expected);

    std::mt19937 random(0x1cafe);
    for (int pass = 0; pass < 16; ++pass) {
        std::string_view remaining(input);
        test::Recorder recorder;
        toolcall::Parser parser(recorder);
        while (!remaining.empty()) {
            const auto chunk = remaining.substr(0, 1 + random() % 257);
            parser.feed(chunk);
            parser.feed({});
            remaining.remove_prefix(chunk.size());
            test::require(parser.pending_prefix_bytes() < 32, "prefix overflow");
        }
        parser.finish();
        test::require(parser.bytes_consumed() == size, "wrong byte count");
        test::expect(recorder.rows, expected);
    }
    return 0;
}
