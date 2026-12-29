// SPDX-License-Identifier: MIT
#include "trace_curator/curator.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using namespace trace_curator;
using View = std::string_view;
namespace fs = std::filesystem;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed: " + #expr); } while (false)

template<class F> void rejects(F run) {
    try { run(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}

struct Directory {
    fs::path path;
    Directory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path()/("trace-tests-" + std::to_string(stamp));
        CHECK(fs::create_directory(path));
    }
    ~Directory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string read(View name) const {
        std::ifstream file(path/(std::string(name)+".jsonl"), std::ios::binary);
        CHECK(file.good());
        return {std::istreambuf_iterator<char>(file), {}};
    }
};

std::string reasoning(unsigned id) {
    std::string s = "Consider the following offsets and check their relative order. ";
    for (unsigned i = 0; i < 140; ++i) s += std::to_string(id*1000+i) + " ";
    return s;
}

const std::string answer = "The final offset is in range and all records are valid.";
std::string row(unsigned id, View repo = "lib", View topic = "io", unsigned tokens = 100) {
    return "{\"id\":" + std::to_string(id) + ",\"repo\":\"" + std::string(repo)
        + "\",\"topic\":\"" + std::string(topic) + "\",\"tokens\":" + std::to_string(tokens)
        + ",\"turns\":[{\"role\":\"user\",\"content\":\"Check the offsets.\"},"
          "{\"role\":\"assistant\",\"reasoning\":\"" + reasoning(id) + "\",\"content\":\"" + answer + "\"}]}";
}

void replace(std::string& s, View before, View after) {
    const auto where = s.find(before);
    CHECK(where != std::string::npos);
    s.replace(where, before.size(), after);
}

std::size_t count(View text, View needle) {
    std::size_t result = 0;
    for (auto at = text.find(needle); at != View::npos; at = text.find(needle, at+needle.size())) ++result;
    return result;
}

void only(const Session& session, View reason, const Config& config = {}) {
    const auto a = analyze(session, config);
    CHECK(a.degraded());
    CHECK(a.quality_score >= 0 && a.quality_score < 1);
    CHECK(a.degraded_reasons.size() == 1);
    CHECK(a.degraded_reasons[0] == reason);
}

std::string hex(const Digest& digest) {
    std::string s;
    for (auto c : digest) {
        s += "0123456789abcdef"[c>>4];
        s += "0123456789abcdef"[c&15];
    }
    return s;
}

void hashes() {
    CHECK(hex(sha256("")) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(hex(sha256("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const auto vector = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(hex(sha256(vector)) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(hex(sha256(std::string(1000000, 'a'))) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    const std::map<std::size_t, std::uint64_t> vectors{
        {0,0x2d06800538d394c2ULL},{3,0x5f4299fc161c9cbbULL},{7,0x0cd2084a62406b69ULL},
        {16,0x8355e3a6f61770dbULL},{17,0x9ef341a99de37328ULL},{128,0x85c6174c7ff4c46bULL},
        {129,0xec7642b431ba3e5aULL},{240,0x375a384d957fe865ULL},{241,0x02e8cd95421c6d02ULL},
        {1024,0xe5d78bafa45b2aa5ULL},{2049,0x6c9600c0e506e2aeULL}};
    std::string input;
    for (const auto& [n, digest] : vectors) {
        while (input.size() < n) input += static_cast<char>(input.size()%251);
        CHECK(xxh3(input) == digest);
    }
}

void parser() {
    const auto raw = R"({"tags":{"repository":"org/\uD83D\uDE80","topic":"net"},"token_count":200,
        "unknown":[true,3.5e-2,{"n":null}],"messages":[
        {"role":"user","content":"Why?"},
        {"content":[{"type":"thinking","thinking":"A\nB\t\"C\""},{"type":"text","text":"ok"}],"role":"assistant"},
        {"type":"tool_call","name":"run","arguments":{"file":"a"}},
        {"type":"tool_result","exit_code":1,"output":"failed"},
        {"role":"assistant","content":"<think>read log</think>done"}]})";
    const auto s = parse_session(raw);
    CHECK(s.repository == "org/\xf0\x9f\x9a\x80" && s.topic == "net" && s.tokens == 200);
    CHECK(s.steps.size() == 7);
    CHECK(s.steps[1].role == Role::reasoning && s.steps[1].text == "A\nB\t\"C\"");
    CHECK(s.steps[2].role == Role::assistant && s.steps[2].text == "ok");
    CHECK(s.steps[3].role == Role::tool_call && s.steps[3].text.find("file") != View::npos);
    CHECK(s.steps[4].role == Role::tool_result && s.steps[4].failed);
    CHECK(s.steps[5].role == Role::reasoning && s.steps[6].text == "done");
    const auto nested = parse_session(R"({"turns":[
        {"role":"user","content":[{"type":"text","text":"<think>do not count</think>"}]},
        {"role":"assistant","content":[{"type":"text","text":"<thinking>count</thinking>reply"}]}]})");
    CHECK(nested.steps.size() == 3 && nested.steps[0].role == Role::user);
    CHECK(nested.steps[1].role == Role::reasoning && nested.steps[1].text == "count");
    CHECK(nested.steps[2].text == "reply");
    const auto keyed = parse_session(R"({"steps":[{"reasoning":"idea"},{"tool_call":"run"},
        {"tool_result":"done","success":true},{"assistant":"reply","tool_calls":[ ]}]})");
    CHECK(keyed.steps.size() == 4 && keyed.steps[1].role == Role::tool_call);
    CHECK(keyed.steps[2].role == Role::tool_result && keyed.steps[3].role == Role::assistant);
    const auto flat = parse_session(R"({"assistant":"answer","thinking":"idea","prompt":"question"})");
    CHECK(flat.steps.size() == 3 && flat.steps[0].role == Role::user);
    CHECK(analyze(flat).tokens == 17);
    const auto utf = parse_session(R"({"reasoning":"\u20ac","assistant":"\u00e9"})");
    Config config;
    config.min_chars = 3;
    only(utf, "too_short_or_truncated", config);
}

void malformed() {
    std::vector<std::string> invalid{
        "", "null", "[]", "{", "{\"a\":\"unterminated", "{}{}", R"({"a":1,})",
        R"({"x":[0,]})", R"({"a":01})", R"({"a":1e})", R"({"x":"\uD800"})",
        R"({"a":"\uDC00"})", R"({"x":"\q"})", R"({"turns":true})", R"({"turns":[{"assistant":true}]})", R"({"tokens":0})",
        R"({"tokens":-2})", R"({"repo":"a","repository":"b"})", R"({"turns":[{"role":"alien"}]})",
        "{\"x\":\"" + std::string("\xc0\xaf") + "\"}", "{\"x\":\"" + std::string("\xed\xa0\x80") + "\"}",
        "{\"x\":" + std::string(65,'[') + "0" + std::string(65,']') + "}"};
    std::string corpus = row(1)+"\r\n";
    for (const auto& bad : invalid) {
        rejects([&] { (void)parse_session(bad); });
        corpus += bad+"\n";
    }
    std::istringstream stream(corpus+row(2));
    Directory dir;
    const auto s = curate(stream, dir.path);
    CHECK(s.malformed == invalid.size() && s.train_sessions == 2 && s.lines == invalid.size()+2);
    std::istringstream errors(dir.read("malformed"));
    std::string line;
    std::size_t n = 0;
    while (std::getline(errors, line)) {
        (void)parse_session(line);
        ++n;
        CHECK(line.find("\"line\":"+std::to_string(n+1)+",") != View::npos);
    }
    CHECK(n == invalid.size());
}

void missing() {
    auto s = parse_session(row(1));
    CHECK(!analyze(s).degraded());
    s.steps[1].text = " \t\r\n";
    s.steps[2].text += answer;
    only(s, "empty_or_missing_reasoning");
    s.steps.erase(s.steps.begin()+1);
    only(s, "empty_or_missing_reasoning");
}

void truncation() {
    auto s = parse_session(row(1));
    Config c;
    c.min_turns = 4;
    only(s, "too_short_or_truncated", c);
    s.steps.back().text = "```cpp\nreturn 0;";
    only(s, "too_short_or_truncated");
    s.steps.back().text = "Here is the result [truncated]";
    only(s, "too_short_or_truncated");
    s.steps.pop_back();
    only(s, "too_short_or_truncated");
    auto raw = row(1);
    raw.insert(1, "\"finish_reason\":\"length\",");
    only(parse_session(raw), "too_short_or_truncated");
    const auto tiny = parse_session(R"({"thinking":"idea","assistant":"yes"})");
    only(tiny, "too_short_or_truncated");
}

void stubs() {
    auto s = parse_session(row(1));
    for (auto stub : {"// TODO", "// FIXME", "NOT_IMPLEMENTED();", "void f() { }", "void f() {\n}"}) {
        s.steps.back().text = std::string("```cpp\n") + stub + "\n```";
        only(s, "high_stub_ratio");
    }
    s.steps.back().text = "TODO is prose.\n```cpp\nint x = 1;\n++x;\n// TODO\nreturn x;\n```";
    CHECK(!analyze(s).degraded());
    Config c;
    c.max_stub_ratio = 0.24;
    only(s, "high_stub_ratio", c);
}

void repetition() {
    auto s = parse_session(row(1));
    for (int i = 0; i < 40; ++i) s.steps.back().text += " repeat this same phrase again";
    only(s, "repetitive_ngram_loop");
    s = parse_session(row(1));
    for (int i = 0; i < 160; ++i) s.steps.push_back({Role::assistant, "try again"});
    only(s, "repetitive_ngram_loop");
}

void errors() {
    auto content = row(20);
    const auto where = content.find("{\"role\":\"assistant\"");
    const auto blocks = R"({"role":"tool","is_error":true,"content":[{"type":"text","text":"first"},{"type":"text","text":"second"}]},)";
    content.insert(where, blocks);
    CHECK(!analyze(parse_session(content)).degraded());
    content.insert(where, R"({"role":"tool_result","content":"Error: read failed"},)");
    only(parse_session(content), "unrecovered_tool_error_streak");
    content = row(20);
    content.insert(where, R"({"type":"tool_call","success":false},{"type":"tool_call","status":"failed"},)");
    only(parse_session(content), "unrecovered_tool_error_streak");
    content.insert(content.find("{\"role\":\"assistant\""), R"({"type":"tool_call","success":true},)");
    CHECK(!analyze(parse_session(content)).degraded());
    auto s = parse_session(row(1));
    const auto payload = R"({"steps":[{"type":"tool_call","name":"test"},
        {"type":"tool_result","success":false},{"type":"tool_call","name":"test"},
        {"type":"tool_result","error":"failed"}]})";
    const auto tools = parse_session(payload);
    s.steps.insert(s.steps.end()-1, tools.steps.begin(), tools.steps.end());
    only(s, "unrecovered_tool_error_streak");
    s.steps.insert(s.steps.end()-1, Step{Role::tool_result, "fixed", false});
    CHECK(!analyze(s).degraded());
    s.steps.insert(s.steps.end()-1, Step{Role::tool_result, "error", true});
    CHECK(!analyze(s).degraded());
}

void exact() {
    for (const auto hash : {ExactHash::xxh3, ExactHash::sha256}) {
        Config c;
        c.hash = hash;
        Deduplicator d(c);
        const auto a = parse_session(row(1));
        auto raw = row(1, "other", "net", 123);
        replace(raw, "Check", "\\u0043heck");
        const auto b = parse_session(raw);
        CHECK(d.insert(a, analyze(a).signature) == Match::unique);
        CHECK(d.insert(b, analyze(b).signature) == Match::exact);
    }
}

void minhash() {
    Deduplicator d;
    auto s = parse_session(row(1));
    const auto first = analyze(s).signature;
    CHECK(first.size() == 64);
    CHECK(d.insert(s, first) == Match::unique);
    replace(s.steps[1].text, "1080", "2080");
    const auto edited = analyze(s).signature;
    CHECK(edited != first);
    CHECK(d.insert(s, edited) == Match::near_duplicate);
    auto other = parse_session(row(2));
    CHECK(d.insert(other, analyze(other).signature) == Match::unique);

    // A shared band is a retrieval hint, never itself a match.
    Deduplicator hot;
    for (unsigned i = 0; i < 2000; ++i) {
        Signature synthetic{};
        std::fill(synthetic.begin()+4, synthetic.end(), i);
        s.steps[1].text = std::to_string(i);
        CHECK(hot.insert(s, synthetic) == Match::unique);
    }
}

void packing() {
    std::vector<std::uint32_t> sizes;
    for (unsigned i = 0; i < 80; ++i) {
        sizes.push_back(4200+i*40);
        sizes.push_back(3950-i*40);
    }
    auto bins = pack_ffd(sizes, 8192);
    CHECK(bins.size() == 80);
    std::size_t total = 0;
    for (const auto& b : bins) {
        CHECK(b.tokens <= 8192 && b.indices.size() == 2);
        total += b.tokens;
    }
    CHECK(static_cast<double>(total) / static_cast<double>(8192*bins.size()) > 0.95);
    std::mt19937 rng(99);
    for (unsigned n = 0; n < 500; ++n) sizes.push_back(1+rng()%8192);
    bins = pack_ffd(sizes, 8192);
    std::vector<std::size_t> order(sizes.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return sizes[a] > sizes[b]; });
    std::vector<Bin> reference;
    for (auto i : order) {
        auto it = std::find_if(reference.begin(), reference.end(),
            [&](const Bin& b) { return b.tokens + sizes[i] <= 8192; });
        if (it == reference.end()) {
            reference.emplace_back();
            it = reference.end()-1;
        }
        it->indices.push_back(i);
        it->tokens += sizes[i];
    }
    CHECK(bins.size() == reference.size());
    for (std::size_t i = 0; i < bins.size(); ++i) {
        CHECK(bins[i].tokens == reference[i].tokens && bins[i].indices == reference[i].indices);
    }
    const std::vector<std::uint32_t> awkward{51,51,51};
    CHECK(pack_ffd(awkward, 100).size() == 3);
    CHECK(pack_ffd({}, 100).empty());
    sizes.push_back(8193);
    rejects([&] { (void)pack_ffd(sizes, 8192); });
    sizes.back() = 0;
    rejects([&] { (void)pack_ffd(sizes, 8192); });
}

void split() {
    std::vector<std::string> lines;
    for (unsigned i = 0; i < 8; ++i) {
        const auto repo = "r"+std::to_string(i);
        const auto topic = i < 4 ? "a" : "b";
        lines.push_back(row(i*3, repo, topic, 60));
        lines.push_back(row(i*3+1, repo, topic, 40));
        lines.push_back(row(i*3+2, repo, "z", 100));
    }
    Config c;
    c.val_fraction = 0.25;
    c.context_len = 100;
    std::set<std::string> previous;
    for (int pass = 0; pass < 2; ++pass) {
        std::stringstream source;
        for (const auto& line : lines) source << line << '\n';
        Directory dir;
        const auto stats = curate(source, dir.path, c);
        CHECK(stats.train_sessions == 18 && stats.val_sessions == 6);
        CHECK(stats.utilization == 1 && stats.val_bins == 4 && stats.train_bins == 12);
        const auto train = dir.read("train"), val = dir.read("val");
        std::set<std::string> current;
        for (unsigned i = 0; i < 8; ++i) {
            const auto repo = "r"+std::to_string(i);
            const auto marker = "\"repo\":\""+repo+"\"";
            const auto a = count(train, marker), b = count(val, marker);
            CHECK((a == 3 && !b) || (!a && b == 3));
            if (b) current.insert(repo);
        }
        CHECK(count(val, "\"topic\":\"a\"") == 3 && count(val, "\"topic\":\"b\"") == 3);
        if (pass == 0) previous = current;
        else CHECK(current == previous);
        std::istringstream packs(train+val);
        std::string line;
        while (std::getline(packs, line)) {
            const auto parsed = parse_session(line);
            CHECK(parsed.tokens == 100);
            const auto start = line.find("repo:r");
            CHECK(start != View::npos);
            const auto marker = "\"repo\":\"" + line.substr(start+5, 2) + "\"";
            const auto n = count(line, "\"session\":");
            CHECK(n == count(line, marker));
            CHECK(n+1 == count(line, "\"topic\":\"" + parsed.topic + "\""));
            CHECK(n == count(line, "\"degraded\":false,\"degraded_reasons\":[]"));
            CHECK(n == (parsed.topic == "z" ? 1u : 2u));
        }
        std::reverse(lines.begin(), lines.end());
    }

    // Singleton topic strata must still contribute to the validation quota.
    std::stringstream singleton;
    for (unsigned i = 0; i < 16; ++i) singleton << row(i, "", std::to_string(i)) << '\n';
    Directory topics;
    const auto fraction = curate(singleton, topics.path, c);
    CHECK(fraction.val_sessions == 4 && fraction.train_sessions == 12);

    // Repositories take precedence over topics, including equal textual keys.
    std::istringstream by_topic(row(1,"","a")+"\n"+row(2,"","a")+"\n"+row(3,"a","a"));
    Directory other;
    const auto stats = curate(by_topic, other.path, c);
    CHECK(stats.val_sessions && stats.train_sessions);
    const auto train = other.read("train"), val = other.read("val");
    CHECK((count(train, "topic:a") == 2 && count(val, "repo:a") == 1) ||
          (count(val, "topic:a") == 2 && count(train, "repo:a") == 1));
}

void mixed() {
    std::string empty = row(11);
    replace(empty, reasoning(11), " ");
    replace(empty, answer, answer+answer);
    std::string cut = row(12);
    cut.insert(1, "\"truncated\":true,");
    std::string stub = row(13);
    replace(stub, answer, "```cpp\\n// TODO\\nvoid run() {}\\n```");
    std::string loop = row(14);
    std::string chatter;
    for (int i = 0; i < 50; ++i) chatter += "let me try that again ";
    replace(loop, reasoning(14), chatter);
    std::string fail = row(15);
    const auto tools = R"({"type":"tool_call","name":"read"},{"type":"tool_result","status":"error"},{"type":"tool_call","name":"read"},{"role":"tool","ok":false},)";
    fail.insert(fail.find("{\"role\":\"assistant\""), tools);
    const std::vector<std::pair<std::string, std::string>> flagged{
        {empty, "empty_or_missing_reasoning"}, {cut, "too_short_or_truncated"},
        {stub, "high_stub_ratio"}, {loop, "repetitive_ngram_loop"},
        {fail, "unrecovered_tool_error_streak"}};
    std::stringstream source;
    for (const auto& [json, reason] : flagged) {
        only(parse_session(json), reason);
        source << json << '\n';
    }
    // A truncated copy arrives first and must never suppress its clean twin.
    source << row(12) << '\n' << row(12) << '\n';
    auto near_copy = row(12);
    replace(near_copy, "12042", "75000");
    source << near_copy << '\n' << row(25, "other") << '\n'
           << row(33, "other", "io", 9000) << '\n' << "{oops\n";
    Directory dir;
    const auto s = curate(source, dir.path);
    CHECK(s.lines == 11 && s.quarantined == 5 && s.exact == 1 && s.near_duplicates == 1);
    CHECK(s.malformed == 1 && s.oversize == 1 && !s.estimated);
    CHECK(s.train_sessions == 1 && s.val_sessions == 1);
    CHECK(dir.read("oversize").find("\"id\":33,") != View::npos);
    const auto positive = dir.read("train")+dir.read("val");
    CHECK(count(positive, "\"degraded\":false") == 2);
    CHECK(count(positive, row(12)) == 1 && count(positive, row(25, "other")) == 1);
    std::istringstream quarantine(dir.read("quarantine"));
    std::string line;
    for (const auto& [json, reason] : flagged) {
        CHECK(std::getline(quarantine, line));
        (void)parse_session(line);
        CHECK(line.find("\"quality_score\":0.") != View::npos);
        CHECK(line.find("\"degraded\":true,\"degraded_reasons\":[\""+reason+"\"]") != View::npos);
        CHECK(line.find(json) != View::npos);
        CHECK(positive.find(json) == View::npos);
    }
    CHECK(!std::getline(quarantine, line));
}

struct Pipe : std::stringbuf {
    using std::stringbuf::stringbuf;
    pos_type seekoff(off_type, std::ios_base::seekdir, std::ios_base::openmode) override {
        throw std::runtime_error("unexpected input seek");
    }
    pos_type seekpos(pos_type, std::ios_base::openmode) override {
        throw std::runtime_error("unexpected input seek");
    }
};

void streaming() {
    Directory dir;
    auto input = row(9, "a\\\"b");
    replace(input, "\"tokens\":100,", "");
    Pipe pipe(input+"\r\n"+row(10));
    std::istream source(&pipe);
    const auto s = curate(source, dir.path);
    CHECK(s.lines == 2 && s.estimated == 1 && s.train_sessions+s.val_sessions == 2);
    CHECK(!fs::exists(dir.path/".curator-work"));
    const auto out = dir.read("train")+dir.read("val");
    CHECK(count(out, "a\\\"b") == 2);
    Directory bad;
    std::istringstream broken;
    broken.setstate(std::ios::badbit);
    bool failed = false;
    try { (void)curate(broken, bad.path); }
    catch (const std::runtime_error&) { failed = true; }
    CHECK(failed && fs::is_empty(bad.path));
    std::istringstream none;
    CHECK(curate(none, bad.path).lines == 0);
    CHECK(bad.read("train").empty() && bad.read("val").empty());
}

void options() {
    Config c;
    c.context_len = 0;
    rejects([&]{ c.validate(); });
    c.context_len = 8192;
    c.val_fraction = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ c.validate(); });
    c.val_fraction = 1;
    c.similarity = 1.1;
    rejects([&]{ c.validate(); });
    c.similarity = 1;
    Directory dir;
    std::istringstream source(row(7));
    CHECK(curate(source, dir.path, c).val_sessions == 1);
    const auto val = dir.read("val");
    bool refused = false;
    try { (void)curate(source, dir.path); }
    catch (const std::runtime_error&) { refused = true; }
    CHECK(refused && dir.read("val") == val);
}
} // namespace

int main(int argc, char** argv) try {
    const std::map<View, void(*)()> cases{
        {"hashes", hashes}, {"parser", parser}, {"malformed", malformed}, {"reasoning", missing},
        {"truncation", truncation}, {"stubs", stubs}, {"repetition", repetition}, {"errors", errors},
        {"exact", exact}, {"minhash", minhash}, {"packing", packing}, {"split", split},
        {"mixed", mixed}, {"streaming", streaming}, {"options", options}};
    if (argc != 2) return 2;
    cases.at(argv[1])();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
