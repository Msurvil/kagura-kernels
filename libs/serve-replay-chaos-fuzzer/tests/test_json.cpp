#include "chaos/replay.hpp"
#include "check.hpp"

int main() {
    const std::string prefix =
        "{\"version\":1,\"seed\":\"18446744073709551615\",\"fault\":\"page_leak\",\"target\":42,\"events\":[";
    const std::string row = "[42,10,32768,\"disconnect\",5,2,1]";
    const auto canonical = prefix + row + "]}";
    const auto parsed = chaos::decode_script(" \t" + prefix + "\r\n " + row + " ] }\n");
    CHECK(parsed.seed == UINT64_MAX);
    CHECK(parsed.injection == chaos::Injection{chaos::Fault::page_leak, 42});
    CHECK(parsed.events.size() == 1);
    CHECK(parsed.events[0] == chaos::Event{42, 10, 32768, chaos::Kind::disconnect, 5, 2, 1});
    CHECK(chaos::encode_script(parsed) == canonical);
    for (std::size_t n = 0; n < canonical.size(); ++n) {
        CHECK(test::rejects([&] { chaos::decode_script(std::string_view(canonical).substr(0, n)); }));
    }
    for (const auto* invalid : {"-1", "+7", " 2", "18446744073709551616", "01", "", "2.5"}) {
        auto text = canonical;
        text.replace(text.find("184467"), 20, invalid);
        CHECK(test::rejects([&] { chaos::decode_script(text); }));
    }
    for (const auto* invalid : {"[1,0,32,\"unknown\",1,1,0]", "[1,0,32,\"stream\",0,1,0]",
                                "[01,0,32,\"stream\",1,1,0]", "[4294967296,0,32,\"stream\",1,1,0]",
                                "[1,0,32,\"stream\",1,1,0,1]", "[1,0,32,\"stream\",1,1,0],", "null"}) {
        CHECK(test::rejects([&] { chaos::decode_script(prefix + invalid + "]}"); }));
    }
    CHECK(test::rejects([&] { chaos::decode_script(canonical + "x"); }));
    CHECK(test::rejects([&] { chaos::decode_script(prefix + row + "," + row + "]}"); }));
    CHECK(test::rejects([&] { chaos::decode_script(std::string(canonical).replace(11, 1, "2")); }));
    CHECK(test::rejects([&] { chaos::parse_fault("missing"); }));
    for (const std::size_t n : {0U, 1U, 1024U}) {
        const auto script = chaos::ChaosScenarioGenerator(33).generate(n);
        CHECK(chaos::decode_script(chaos::encode_script(script)) == script);
    }
}
