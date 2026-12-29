// SPDX-License-Identifier: MIT
#include <toolcall_stream_parser/parser.hpp>

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace toolcall;
using namespace std::string_literals;
using namespace std::string_view_literals;
using enum WarningCode;

enum class Kind { content, reasoning, begin, args, end, warning };

struct Record {
    Kind kind;
    CallId id;
    std::string data;
    WarningCode code = unclosed_think;
    bool operator==(const Record&) const = default;
};
using Events = std::vector<Record>;

Record content(std::string_view s) { return {Kind::content, 0, std::string(s)}; }
Record reasoning(std::string_view s) { return {Kind::reasoning, 0, std::string(s)}; }
Record begin(CallId id, std::string_view s) { return {Kind::begin, id, std::string(s)}; }
Record args(CallId id, std::string_view s) { return {Kind::args, id, std::string(s)}; }
Record end(CallId id) { return {Kind::end, id, {}}; }
Record warn(WarningCode code, CallId id = 0) { return {Kind::warning, id, {}, code}; }

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

// Own callback data immediately. Only contiguous fragments of the same
// channel and call coalesce. Every other event is an ordering boundary.
struct Recorder {
    Events events;
    CallId active = 0, last = 0;

    void delta(Kind kind, CallId id, std::string_view bytes) {
        require(!bytes.empty() && active == id, "invalid delta");
        if (!events.empty() && events.back().kind == kind && events.back().id == id)
            events.back().data.append(bytes);
        else events.push_back({kind, id, std::string(bytes)});
    }
    void record(ContentDelta e) { delta(Kind::content, 0, e.text); }
    void record(ReasoningDelta e) { delta(Kind::reasoning, 0, e.text); }
    void record(ToolCallBegin e) {
        require(!active && !e.name.empty() && e.id == last + 1, "invalid begin");
        active = last = e.id;
        events.push_back(begin(e.id, e.name));
    }
    void record(ToolCallArgsDelta e) { delta(Kind::args, e.id, e.json_fragment); }
    void record(ToolCallEnd e) {
        require(active && active == e.id && events.back().kind == Kind::args, "invalid end");
        active = 0;
        events.push_back(end(e.id));
    }
    void record(ParseWarning e) {
        require(!e.message.empty() && active == e.id, "invalid warning");
        active = 0;
        events.push_back(warn(e.code, e.id));
    }
    void operator()(const Event& e) {
        std::visit([this](auto item) { record(item); }, e);
    }
};

struct Scenario {
    std::string text;
    Events expected;
    Markers markers{};
    Delivery delivery = Delivery::streaming;
};

std::string tool(std::string_view body) {
    return "<tool_call>"s + std::string(body) + "</tool_call>";
}

std::vector<Scenario> scenarios() {
    const auto lookup = tool(R"({"name":"lookup","arguments":{"x":1}})");
    const auto ping = tool(R"({"name":"ping","arguments":{}})");
    const auto incomplete = "<tool_call>{\"name\":\"f\",\"arguments\":[1,2"s;
    const auto malformed = tool(R"({"name":"f","arguments":[1,]})");
    const auto wrong_name = tool(R"({"name":7,"arguments":{"v":"\"</tool_call><think>x</think>"}})");
    const auto wrong_escape = tool(R"({"name":"f","arguments":"\q</tool_call><think>x</think>"})");
    const auto bad_xml = tool("<function=f><parameter=x>oops</wrong></function>");
    const auto tricky = R"({"x":"\"</tool_call>\\","y":["<think>",{"z":"\\\"</tool_call>"}]})";
    const Markers named{"[[T]]", "[[/T]]", "[[C]]", "[[/C]]"};
    const Markers overlap{"aaab", "babb", "aaca", "xyxy!"};

    std::vector<Scenario> cases{
        {"", {}},
        {"hi\0there"s, {content("hi\0there"sv)}},
        {"nothing <t", {content("nothing <t")}},
        {"<this is normal text", {content("<this is normal text")}},
        {"<think_ <think/ <tool_c <to", {content("<think_ <think/ <tool_c <to")}},
        {"</think> </tool_call>", {content("</think> </tool_call>")}},
        {"ok<think></think>!", {content("ok!")}},
        {"<<<think><</think>!", {content("<<"), reasoning("<"), content("!")}},
        {"<thi<think>x</thin</think>y", {content("<thi"), reasoning("x</thin"), content("y")}},
        {"a<think>one</think>b<think>two</think>c",
         {content("a"), reasoning("one"), content("b"), reasoning("two"), content("c")}},
        {"<think>" + ping + "</think>", {reasoning(ping)}},
        {"<think><think>x</think>", {reasoning("<think>x")}},
        {"<think>why</thi", {reasoning("why</thi"), warn(unclosed_think)}},
        {"<think>", {warn(unclosed_think)}},
        {"A<think>\0\xff</think>B"s, {content("A"), reasoning("\0\xff"sv), content("B")}},
        {lookup, {begin(1, "lookup"), args(1, R"({"x":1})"), end(1)}},
        {"pre" + ping + lookup + "post",
         {content("pre"), begin(1, "ping"), args(1, "{}"), end(1),
          begin(2, "lookup"), args(2, R"({"x":1})"), end(2), content("post")}},
        {"<think>plan</think>" + ping + "done", {reasoning("plan"), begin(1, "ping"),
                                                  args(1, "{}"), end(1), content("done")}},
        {tool(R"({"name":"f","arguments":)"s + tricky + "}"),
         {begin(1, "f"), args(1, tricky), end(1)}},
        {tool(R"({"name":"</tool_call>","arguments":"</tool_call>"})"),
         {begin(1, "</tool_call>"), args(1, R"("</tool_call>")"), end(1)}},
        {tool(R"(  {"arguments" : [ true, false, null, -0.12E+30 ] , "meta":{"name":1},"name":"n"}  )"),
         {begin(1, "n"), args(1, "[ true, false, null, -0.12E+30 ]"), end(1)}},
        {tool(R"({"na\u006de":"a\"b\\c\n\u00e9\ud83d\ude00","arg\u0075ments":true})"),
         {begin(1, "a\"b\\c\né😀"), args(1, "true"), end(1)}},
        {tool(R"({"name":"東京","arguments":{"嵐":"⛈️"}})"),
         {begin(1, "東京"), args(1, R"({"嵐":"⛈️"})"), end(1)}},
        {tool(R"({"name":"n", "arguments" : -1.75e-02  ,"extra":[{},[]]})"),
         {begin(1, "n"), args(1, "-1.75e-02"), end(1)}},
        {tool(R"({"name":"n","arguments":null})"), {begin(1, "n"), args(1, "null"), end(1)}},
        {"x<tool_call>", {content("x"), warn(unclosed_tool), content("<tool_call>")}},
        {incomplete, {begin(1, "f"), args(1, "[1,2"), warn(unclosed_tool, 1), content(incomplete)}},
        {ping.substr(0, ping.size() - 1),
         {begin(1, "ping"), args(1, "{}"), warn(unclosed_tool, 1),
          content(ping.substr(0, ping.size() - 1))}},
        {tool(""), {warn(malformed_json), content(tool(""))}},
        {tool("nope") + "<think>ok</think>", {warn(malformed_json), content(tool("nope")), reasoning("ok")}},
        {malformed + ping, {begin(1, "f"), args(1, "[1,"), warn(malformed_json, 1), content(malformed),
                            begin(2, "ping"), args(2, "{}"), end(2)}},
        {malformed + ping, {warn(malformed_json), content(malformed), begin(1, "ping"),
                            args(1, "{}"), end(1)}, {}, Delivery::validated},
        {wrong_name + ping, {warn(malformed_json), content(wrong_name),
                             begin(1, "ping"), args(1, "{}"), end(1)}},
        {wrong_escape, {begin(1, "f"), args(1, "\"\\"), warn(malformed_json, 1),
                        content(wrong_escape)}},
        {incomplete, {warn(unclosed_tool), content(incomplete)}, {}, Delivery::validated},
        {tool("<function=weather>\n<parameter=city>New York</parameter>"
              "<parameter=zip>007</parameter>\n</function>"),
         {begin(1, "weather"), args(1, R"({"city":"New York","zip":"007"})"), end(1)}},
        {tool(R"(<function name="f"><parameter name='x'>a &amp; b &quot;\&lt;</parameter></function>)"),
         {begin(1, "f"), args(1, R"({"x":"a & b \"\\<"})"), end(1)}},
        {tool("<name> f </name><arguments><a>1</a><b></b></arguments>"),
         {begin(1, "f"), args(1, R"({"a":"1","b":""})"), end(1)}},
        {tool("<tool><name>A&amp;B</name><parameters><param name=\"a&quot;b\">"
              "&#x1f600;\n&#65;</param></parameters></tool>"),
         {begin(1, "A&B"), args(1, R"({"a\"b":"😀\u000aA"})"), end(1)}},
        {tool("<function=f></function>"), {begin(1, "f"), args(1, "{}"), end(1)}},
        {bad_xml, {begin(1, "f"), args(1, R"({"x":"oops)"), warn(malformed_xml, 1), content(bad_xml)}},
        {"a[[T]]r[[/T]][[C]]{\"name\":\"n\",\"arguments\":\"[[/C]]\"}[[/C]]z",
         {content("a"), reasoning("r"), begin(1, "n"), args(1, "\"[[/C]]\""), end(1), content("z")}, named},
        {"aaaaabbbababb!", {content("aa"), reasoning("bba"), content("!")}, overlap},
        {R"(aaaca{"name":"n","arguments":{}}xyxy!)",
         {content("a"), begin(1, "n"), args(1, "{}"), end(1)}, overlap},
        {"CALL\n{\"name\":\"n\",\"arguments\":0}\nEND",
         {begin(1, "n"), args(1, "0"), end(1)}, {"WHY", "STOP", "CALL", "\nEND"}},
        {R"(X{{{"name":"n","arguments":{"s":"}}"}}}}Y)",
         {content("X"), begin(1, "n"), args(1, R"({"s":"}}"})"), end(1), content("Y")},
         {"((", "))", "{{", "}}"}},
    };

    for (std::string_view invalid : {
        R"({})", R"({"name":"f"})", R"({"arguments":{}})", R"({"name":"","arguments":1})",
        R"({"name":1,"arguments":1})", R"({"name":"a","name":"b","arguments":0})",
        R"({"arguments":1,"arguments":2,"name":"f"})", R"({"name":"n","arguments":0}x)",
        R"({"name":"n","arguments":1)", R"({"name":"n" "arguments":2})",
        R"({"name":"n","arguments":false,})", R"({"name":"n","arguments":[1 2]})",
        R"({"name":"n","arguments":01})", R"({"name":"n","arguments":-})",
        R"({"name":"n","arguments":2.})", R"({"name":"n","arguments":1e+})",
        R"({"name":"n","arguments":tru})", R"({"name":"n","arguments":"\q"})",
        R"({"name":"n","arguments":"\ud800"})", R"({"name":"\udc00","arguments":1})",
        "{\"name\":\"n\",\"arguments\":\"\xed\xa0\x80\"}",
        "{\"name\":\"n\",\"arguments\":\"bad\nline\"}"
    }) {
        cases.push_back({tool(invalid), {warn(malformed_json), content(tool(invalid))},
                         {}, Delivery::validated});
    }

    for (std::string_view invalid : {
        "<name></name>", "<function=f>", "<name>x</name><arguments><x></arguments>",
        "<function=f><parameter=x>&bad;</parameter></function>",
        "<name>f</name><parameters><a>1</a>", "<name>f</name>trailing"
    }) {
        cases.push_back({tool(invalid), {warn(malformed_xml), content(tool(invalid))},
                         {}, Delivery::validated});
    }
    return cases;
}

template<class Split>
Events parse(const Scenario& test, Split width) {
    Recorder log;
    Parser parser(std::ref(log), test.markers, test.delivery);
    std::string_view text = test.text;
    parser.feed({});
    while (!text.empty()) {
        const auto size = std::min<std::size_t>(width(), text.size());
        parser.feed(text.substr(0, size));
        text.remove_prefix(size);
    }
    parser.finish();
    parser.finish();
    require(!log.active, "unfinished call");
    return std::move(log.events);
}

void compare(const Events& got, const Events& want, std::size_t index, std::string_view group) {
    if (got == want) return;
    std::cerr << group << " case " << index << " got " << got.size()
              << " events, expected " << want.size() << '\n';
    for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        if (got[i] != want[i]) {
            std::cerr << "event " << i << " got [" << got[i].data
                      << "] expected [" << want[i].data << "]\n";
            break;
        }
    }
    throw std::runtime_error("event mismatch");
}

void lifecycle() {
    Recorder log;
    Parser parser(std::ref(log));
    parser.feed("text<thi");
    require(log.events == Events{content("text")}, "held ordinary text");
    parser.feed("s<think>a</th");
    require(log.events == Events{content("text<this"), reasoning("a")}, "held reasoning");
    parser.feed(R"(ink><tool_call>{"name":"f",)");
    require(log.events.back() == begin(1, "f"), "late tool name");
    parser.feed(R"("arguments":{"x":"ab)");
    require(log.events.back() == args(1, R"({"x":"ab)"), "late argument delta");
    parser.feed(R"(c"}}</tool_call)");
    require(log.events.back() == args(1, R"({"x":"abc"})"), "committed before tag end");
    parser.feed(">");
    require(log.events.back() == end(1), "late end");
    parser.finish();
    bool rejected = false;
    try { parser.feed("x"); } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "accepted input after finish");

    Recorder verified;
    Parser validated(std::ref(verified), {}, Delivery::validated);
    validated.feed(R"(<tool_call>{"name":"f","arguments":{}})");
    require(verified.events.empty(), "early validated delivery");
    validated.feed("</tool_call>");
    require(verified.events == Events{begin(1, "f"), args(1, "{}"), end(1)}, "validated delivery");
    validated.finish();

    for (const Markers& markers : {Markers{"", "a", "b", "c"}, Markers{"a", "b", "ab", "c"}}) {
        rejected = false;
        try { Parser invalid(std::ref(log), markers); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "accepted ambiguous markers");
    }
    const std::string deep = std::string(8192, '[') + "0" + std::string(8192, ']');
    const Scenario nested{tool(R"({"name":"d","arguments":)" + deep + "}"),
                          {begin(1, "d"), args(1, deep), end(1)}};
    require(parse(nested, [] { return 1u; }) == nested.expected, "deep nesting");
}

void check_scenarios() {
    const auto cases = scenarios();
    std::size_t splits = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& test = cases[i];
        const auto whole = parse(test, [&] { return test.text.size(); });
        compare(whole, test.expected, i, "expected");
        compare(parse(test, [] { return 1u; }), whole, i, "byte");
        for (std::size_t cut = 1; cut < test.text.size(); ++cut) {
            auto first = cut;
            compare(parse(test, [&] { return std::exchange(first, test.text.size()); }),
                    whole, i, "split");
            ++splits;
        }
    }
    lifecycle();
    std::cout << cases.size() << " scenarios, " << splits << " two-way splits, lifecycle and depth OK\n";
}

void fuzz() {
    const auto cases = scenarios();
    std::mt19937 rng(0x544f4f4cU);
    auto pick = [&](std::size_t n) { return static_cast<std::size_t>(rng()) % n; };
    constexpr auto noise = "<t/thi_nkoolca>\"\\{}:[], 0\t\n\0\xff"sv;
    for (std::size_t i = 0; i < 10000; ++i) {
        const auto& sample = cases[pick(cases.size())];
        Scenario test{sample.text, {}, sample.markers, pick(4) == 0 ? Delivery::validated
                                                                    : Delivery::streaming};
        if (pick(2)) test.text += cases[pick(cases.size())].text;
        switch (pick(5)) {
        case 0: test.text.resize(pick(test.text.size() + 1)); break;
        case 1:
            if (!test.text.empty()) test.text[pick(test.text.size())] = noise[pick(noise.size())];
            break;
        case 2:
            for (int n = 0; n < 3; ++n)
                test.text.insert(pick(test.text.size() + 1), 1, noise[pick(noise.size())]);
            break;
        default: break;
        }
        const auto whole = parse(test, [&] { return test.text.size(); });
        compare(parse(test, [&] { return 1 + pick(13); }), whole, i, "random");
    }
    std::cout << "10000 deterministic randomized chunkings and mutations OK\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && argv[1] == "scenarios"sv) check_scenarios();
        else if (argc == 2 && argv[1] == "fuzz"sv) fuzz();
        else return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
