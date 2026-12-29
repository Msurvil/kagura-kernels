#include "traj/pipeline.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace traj;
using View = std::string_view;
namespace fs = std::filesystem;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    "check failed at line " + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class F>
void throws(F operation) {
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected an exception");
}

struct File {
    fs::path path = "test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tpk";
    ~File() {
        std::error_code ec;
        fs::remove(path, ec);
    }
    Stats pack_text(std::string input, Limits limits = {}, DedupConfig config = {}) const {
        std::istringstream stream(std::move(input));
        ShardWriter writer(path);
        return pack(stream, writer, Redactor{}, limits, config);
    }
};

const std::string question = R"({"role":"user","content":"Inspect the code"})";
const std::string answer = R"({"role":"assistant","content":"Checks passed"})";
const std::string call = R"({"role":"tool_call","content":"check","id":"check"})";
const std::string result = R"({"role":"tool_result","content":"all clear","tool_call_id":"check"})";
const std::string simple = "{\"messages\":[" + question + "," + answer + "]}";
const std::string full = "{\"messages\":[" + question + "," + call + "," + result + "," + answer + "]}";

std::string session(View user, View assistant) {
    return R"({"messages":[{"role":"user","content":")" + std::string(user) +
        R"("},{"role":"assistant","content":")" + std::string(assistant) + "\"}]}";
}

void parser() {
    Parser p;
    CHECK(p.parse(full) == Reject::none);
    auto turns = p.turns();
    CHECK(turns.size() == 4);
    CHECK(turns[0].content.data() == full.data() + full.find("Inspect"));
    CHECK(turns[2].role == Role::tool_result);
    auto json = R"( {"extra":[null, true, false, 0, -1.23E+4, {"nested":"\u0041"}],
        "turns":[{"content":"quote\" \\ \/ \b\f\n\r\t","r\u006fle":"user"},
        {"role":"assistant","content":"\u0041\u00f1\u20ac\ud83d\ude80"}]} )";
    CHECK(p.parse(json) == Reject::none);
    CHECK(p.turns()[0].content == "quote\" \\ / \b\f\n\r\t");
    CHECK(p.turns()[1].content == "Añ€🚀");
    auto unicode = session("café 🚀", "test 日本語");
    CHECK(p.parse(unicode) == Reject::none);
    CHECK(p.turns()[1].content == "test 日本語");
}

void malformed() {
    Parser p;
    for (std::size_t n = 0; n < full.size(); ++n)
        CHECK(p.parse(View(full).substr(0, n)) != Reject::none);
    for (auto bad : {"", "null", "{}", "[]", "{\"messages\":[]", "{\"messages\":[,]}",
                     "{\"messages\":[],\"turns\":[]}", R"({"messages":[{"role":"user","content":3}]})",
                     R"({"messages":[{"role":"user","role":"user","content":"x"}]})",
                     R"({"messages":[{"role":"unknown","content":"x"}]})"})
        CHECK(p.parse(bad) == Reject::malformed);
    for (auto bad : {"01", "1.", "0e", "+1", "1e-", "[1,]", "truex", "{\"x\":1,}", "{:}"})
        CHECK(p.parse("{\"extra\":" + std::string(bad) + "," + simple.substr(1)) == Reject::malformed);
    for (auto bad : {"\\x", "\\ud800", "\\udfff", "\\ud800\\u0041", "\\u12zz", "\t",
                     "\x80", "\xc0\xaf", "\xe0\x80\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80"})
        CHECK(p.parse(session("invalid text", bad)) == Reject::malformed);
    CHECK(p.parse(simple + " garbage") == Reject::malformed);
    CHECK(p.parse("{\"extra\":" + std::string(100, '[') + "0" + std::string(100, ']') +
                  "," + simple.substr(1)) == Reject::malformed);
    CHECK(p.parse(simple) == Reject::none);
    CHECK(p.parse(R"({"truncated":true,)" + simple.substr(1)) == Reject::failed);
    CHECK(p.parse(R"({"error":{"message":"failure"},)" + simple.substr(1)) == Reject::failed);
}

void tools() {
    Parser p;
    auto chain = [&](const std::string& body) {
        return p.parse("{\"messages\":[" + question + "," + body + "]}");
    };
    CHECK(chain(answer + "," + call + "," + result + "," + call + "," + result + "," +
                answer + "," + question + "," + answer) == Reject::none);
    CHECK(chain(call) == Reject::incomplete);
    CHECK(chain(call + "," + result) == Reject::incomplete);
    CHECK(chain(call + "," + answer) == Reject::incomplete);
    CHECK(chain(result + "," + answer) == Reject::incomplete);
    CHECK(chain(call + "," + call + "," + result + "," + answer) == Reject::incomplete);
    CHECK(chain(call + "," + R"({"role":"tool_result","content":"ok","call_id":"other"},)" +
                answer) == Reject::incomplete);
    for (auto error : {R"("is_error":true)", R"("status":"error")", R"("error":{"code":5})",
                       R"("exit_code":1)", R"("success":false)", R"("ok":false)"}) {
        auto failed = result.substr(0, result.size() - 1) + "," + error + "}";
        CHECK(chain(call + "," + failed + "," + answer) == Reject::failed);
    }
    CHECK(chain(answer.substr(0, answer.size() - 1) + R"(,"finish_reason":"length"})") == Reject::failed);
    CHECK(chain(call + "," + result.substr(0, result.size() - 1) +
                R"(,"error":null,"exit_code":0,"ok":true},)" + answer) == Reject::none);
}

void short_sessions() {
    Parser p;
    CHECK(p.parse("{\"messages\":[]}") == Reject::too_short);
    CHECK(p.parse(session("a", "b")) == Reject::too_short);
    CHECK(p.parse(session("      ", "long answer")) == Reject::too_short);
    CHECK(p.parse(session("long input", "\\t\\n")) == Reject::too_short);
    Limits limits;
    limits.min_turns = 3;
    CHECK(p.parse(simple, limits) == Reject::too_short);
    limits.max_turns = 3;
    CHECK(p.parse(full, limits) == Reject::oversized);
    limits.min_bytes = 200;
    CHECK(p.parse(simple, limits) == Reject::too_short);
}

void redaction() {
    Redactor r(false);
    r.literal("alpha", "beta");
    r.literal("beta", "recursive");
    r.prefix("private:", "hidden");
    r.pattern("ref-[A-Z][0-9]+", "number");
    r.pattern("v??", "wildcard");
    r.pattern("\\+", "plus");
    std::string output = "before ";
    CHECK(r.append("alpha private:<TEST> ref-X12345 v01 +", output) == 5);
    CHECK(output == "before beta hidden number wildcard plus");
    output.clear();
    CHECK(r.append("prefix private:EXAMPLE, ref-ABC private:value;", output) == 2);
    CHECK(output == "prefix hidden, ref-ABC hidden;");
    throws([&] { r.literal(""); });
    for (auto bad : {"", "+", "[]", "a+b", "[z-a]", "a\\", "[x"}) throws([&] { r.pattern(bad); });
    auto json = session("test to\\u006ben=EXAMPLE", "Bearer EXAMPLE, keep this");
    Parser p;
    CHECK(p.parse(json) == Reject::none);
    auto cleaned = encode(p.turns(), Redactor{}, 100, output);
    CHECK(cleaned.replacements == 2);
    auto decoded = decode(output);
    CHECK(decoded[0].content == "test [REDACTED]");
    CHECK(decoded[1].content == "[REDACTED], keep this");
    CHECK(output.find("EXAMPLE") == std::string::npos);
}

void clamping() {
    File file;
    Limits limits;
    limits.tool_bytes = 5;
    auto replace = [](std::string text) {
        auto line = full;
        line.replace(line.find("all clear"), 9, text);
        return line;
    };
    auto s = file.pack_text(replace("abc🚀" + std::string(400000, 'z')) + "\n" +
                            replace("abc🚀tail"), limits);
    CHECK(s.clamped == 2 && s.exact == 1 && s.written == 1);
    CHECK(ShardReader(file.path).read(0)[2].content == "abc");
    limits.tool_bytes = 12;
    s = file.pack_text(replace("token=EXAMPLE"), limits);
    CHECK(s.replacements == 1 && !s.clamped);
    CHECK(ShardReader(file.path).read(0)[2].content == "[REDACTED]");
}

Fingerprint sketch(View text) {
    std::string bytes;
    TurnView turn{Role::assistant, text};
    static const Redactor pass(false);
    encode({&turn, 1}, pass, 1, bytes);
    return fingerprint(bytes);
}

void dedup_exact() {
    Deduplicator seen({128});
    auto a = sketch("implement a buffered line reader");
    CHECK(seen.check_and_insert(a) == Match::distinct);
    CHECK(seen.check_and_insert(a) == Match::exact);
    auto b = sketch("sort the vector of integers");
    CHECK(seen.check_and_insert(b) == Match::distinct);
    CHECK(a.hash != b.hash);
    CHECK(seen.check_and_insert(a) == Match::exact);
    CHECK(jaccard(a, a) == 1);
    File file;
    auto stats = file.pack_text(session("token=FIRST", "inspect code") + "\n" +
                                session("token=SECOND", "inspect code"));
    CHECK(stats.exact == 1 && stats.written == 1);
}

void dedup_near() {
    std::string original, changed, distinct;
    for (int i = 0; i < 1000; ++i) {
        auto id = std::to_string(i);
        original += "variable_" + id + " ";
        changed += (i % 20 ? "variable_" : "other_") + id + " ";
        distinct += "counter_" + id + " ";
    }
    auto a = sketch(original), b = sketch(changed), c = sketch(distinct);
    CHECK(a.hash != b.hash && jaccard(a, b) >= DedupConfig{}.jaccard && jaccard(a, c) < 0.1);
    auto sparse = sketch("single");
    auto pair = sketch("single extra");
    CHECK(jaccard(sparse, pair) == 0.5);
    Deduplicator seen({128});
    CHECK(seen.check_and_insert(a) == Match::distinct);
    CHECK(seen.check_and_insert(b) == Match::near);
    CHECK(seen.check_and_insert(c) == Match::distinct);
    Deduplicator dense({16});
    std::string unbroken(4096, 'x');
    CHECK(dense.check_and_insert(sketch(unbroken)) == Match::distinct);
    unbroken.back() = 'y';
    CHECK(dense.check_and_insert(sketch(unbroken)) == Match::near);
    // Isolate each threshold, including the boundary for three flipped bits.
    auto h = c;
    h.simhash = a.simhash ^ 0x100010001ULL;
    Deduplicator sim({64, 3, 1.0}), strict({64, 2, 1.0});
    CHECK(sim.check_and_insert(a) == Match::distinct);
    CHECK(sim.check_and_insert(h) == Match::near);
    CHECK(strict.check_and_insert(a) == Match::distinct);
    CHECK(strict.check_and_insert(h) == Match::distinct);
    auto m = c;
    m.simhash = ~a.simhash;
    std::copy_n(a.minhash.begin(), 56, m.minhash.begin());
    Deduplicator min({64, 0, 0.875}), higher({64, 0, 0.9});
    CHECK(min.check_and_insert(a) == Match::distinct);
    CHECK(min.check_and_insert(m) == Match::near);
    CHECK(higher.check_and_insert(a) == Match::distinct);
    CHECK(higher.check_and_insert(m) == Match::distinct);
    // A frequently repeated keyword must not swamp the variable identifiers.
    Deduplicator logs({256});
    for (int row = 0; row < 100; ++row) {
        std::string log;
        for (int i = 0; i < 80; ++i)
            log += "PASS block_" + std::to_string(row * 80 + i) + " ";
        CHECK(logs.check_and_insert(sketch(log)) == Match::distinct);
    }
}

void dedup_window() {
    Deduplicator d({2});
    auto a = sketch("one message"), b = sketch("another question"), c = sketch("third reply");
    CHECK(d.check_and_insert(a) == Match::distinct);
    CHECK(d.check_and_insert(b) == Match::distinct);
    CHECK(d.check_and_insert(a) == Match::exact);
    CHECK(d.check_and_insert(c) == Match::distinct);
    CHECK(d.check_and_insert(a) == Match::distinct);
    // Force every exact lookup to use the same bucket. Exercise insertion
    // above and below existing branches, eviction and node reuse.
    Deduplicator collisions({37, 0, 1.0});
    auto key = [](std::uint64_t n) {
        auto fp = sketch(std::to_string(n));
        fp.hash = (n * 0x9e3779b185ebca87ULL) << 8;
        return fp;
    };
    for (unsigned i = 0; i < 2000; ++i) {
        CHECK(collisions.check_and_insert(key(i)) == Match::distinct);
        for (auto n : {i, i / 2, i > 36 ? i - 36 : 0u})
            if (i - n < 37) CHECK(collisions.check_and_insert(key(n)) == Match::exact);
    }
    CHECK(collisions.check_and_insert(key(0)) == Match::distinct);
    Deduplicator disabled({0});
    CHECK(disabled.check_and_insert(a) == Match::distinct);
    CHECK(disabled.check_and_insert(a) == Match::distinct);
    throws([] { Deduplicator invalid({32, 65, 1}); });
    throws([] { Deduplicator invalid({32, 1, -0.1}); });
    throws([] { Deduplicator invalid({1u << 20}); });
}

void roundtrip() {
    File file;
    auto many = simple.substr(0, simple.size() - 2) + "," + question + "," + answer + "]}";
    auto third = session("show the output", "line\\nquote\\\" and slash\\\\\\u0000tail");
    auto stats = file.pack_text(full + "\n" + many + "\n" + third, {}, {0});
    CHECK(stats.lines == 3 && stats.written == 3);
    CHECK(fs::file_size(file.path) % 64 == 0);
    ShardReader reader(file.path);
    CHECK(reader.size() == 3);
    auto e0 = reader.entry(0), e1 = reader.entry(1), e2 = reader.entry(2);
    CHECK(e0.offset == 64 && e1.offset % 64 == 0 && e2.offset % 64 == 0);
    CHECK(e0.offset + e0.length <= e1.offset && e1.offset + e1.length <= e2.offset);
    CHECK(e0.turns == 4 && e1.turns == 4 && e2.turns == 2);
    CHECK(reader.read(2)[1].content == View("line\nquote\" and slash\\\0tail", 27));
    auto chain = reader.read(0);
    CHECK(chain[1].role == Role::tool_call && chain[1].content == "check");
    CHECK(chain[2].role == Role::tool_result && chain[2].content == "all clear");
    CHECK(reader.read(1)[2].role == Role::user);
    CHECK(reader.read(0)[3].content == "Checks passed");
    throws([&] { reader.read(3); });
    throws([] { decode("xyz"); });
    throws([] { decode(View("\0\xff\xff\xff\xff", 5)); });
}

void corruption() {
    CHECK(crc32c("123456789") == 0xe3069283U);
    CHECK(crc32c("56789", crc32c("1234")) == 0xe3069283U);
    CHECK(crc32c("") == 0);
    File file;
    CHECK(file.pack_text(full).written == 1);
    auto size = fs::file_size(file.path);
    auto e = ShardReader(file.path).entry(0);
    auto flip = [&](std::uint64_t offset) {
        std::fstream f(file.path, std::ios::in | std::ios::out | std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.seekg(static_cast<std::streamoff>(offset));
        auto c = f.get();
        f.seekp(static_cast<std::streamoff>(offset));
        f.put(static_cast<char>(c ^ 1));
        f.close();
    };
    for (auto offset : std::vector<std::uint64_t>{8, 60, e.offset + 5, e.offset + e.length,
                                                  size - 64, size - 48, size - 1}) {
        flip(offset);
        throws([&] { ShardReader(file.path).read(0); });
        flip(offset);
        CHECK(ShardReader(file.path).read(0).size() == 4);
    }
    fs::resize_file(file.path, size - 1);
    throws([&] { ShardReader reader(file.path); });
    fs::resize_file(file.path, 20);
    throws([&] { ShardReader reader(file.path); });
}

void streaming() {
    File file;
    Limits limits;
    limits.line_bytes = 600000;
    auto large = session(std::string(530000, 'z'), "finished");
    auto input = std::string(700000, 'x') + "\n" + large + "\r\n\n" +
                 full.substr(0, full.size() - 2) + "\n" + simple + "\n" + simple;
    auto s = file.pack_text(input, limits);
    CHECK(s.lines == 6 && s.written == 2 && s.bytes == input.size());
    CHECK(s.oversized == 1 && s.malformed == 2 && s.exact == 1);
    CHECK(ShardReader(file.path).read(0)[0].content.size() == 530000);
    limits.line_bytes = simple.size();
    s = file.pack_text(simple + "\n" + std::string(800000, 'q'), limits);
    CHECK(s.written == 1 && s.oversized == 1);
    s = file.pack_text("");
    CHECK(!s.written && !s.lines && !ShardReader(file.path).size());
    CHECK(fs::file_size(file.path) == 64);
    std::string repeated;
    for (int i = 0; i < 3000; ++i) repeated += simple + '\n';
    s = file.pack_text(std::move(repeated), {}, {0});
    CHECK(s.written == 3000);
    CHECK(ShardReader(file.path).read(2999)[1].content == "Checks passed");
    std::istringstream broken;
    broken.setstate(std::ios::badbit);
    ShardWriter writer(file.path);
    throws([&] { pack(broken, writer, Redactor{}); });
}
} // namespace

int main(int argc, char** argv) {
    const std::pair<View, void (*)()> tests[] = {
        {"parser", parser}, {"malformed", malformed}, {"tools", tools},
        {"short_sessions", short_sessions}, {"redaction", redaction}, {"clamping", clamping},
        {"dedup_exact", dedup_exact}, {"dedup_near", dedup_near}, {"dedup_window", dedup_window},
        {"roundtrip", roundtrip}, {"corruption", corruption}, {"streaming", streaming}
    };
    if (argc != 2) return 2;
    try {
        for (auto [name, test] : tests) {
            if (name == argv[1]) {
                test();
                return 0;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 2;
}
