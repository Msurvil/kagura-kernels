#include "loadgen/loadgen.hpp"
#include "json.hpp"
#include "net.hpp"
#include "protocol.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sstream>
#include <thread>

namespace {
using namespace loadgen;
using namespace std::chrono_literals;
using Array = json::Value::Array;
using namespace std::string_literals;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + " failed " #expr); } while (false)

template<class F>
void rejects(F operation) {
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

bool nearly_equal(double a, double b) { return std::abs(a - b) < 1e-10; }

void json_test() {
    const auto value = json::parse(R"( {"x":[null, false,true,-1.25e+2,"\uD83D\uDE80"]} )");
    const auto& a = value.at("x").as<Array>();
    CHECK(a.size() == 5 && a[0].is_null() && !a[1].as<bool>() && a[2].as<bool>());
    CHECK(a[3].as<double>() == -125);
    CHECK(a[4].as<std::string>() == "\xf0\x9f\x9a\x80");
    const auto text = "a\0b\r\n\t\"\\\x1f\xe2\x98\x83"s;
    CHECK(json::parse(json::quote(text)).as<std::string>() == text);
    const std::string_view esc_json = R"("\b\f\n\r\t\\\/\"\u00E9")";
    CHECK(json::parse(esc_json).as<std::string>() == "\b\f\n\r\t\\/\"\xc3\xa9");
    for (auto input : {"", "[1,]", R"({"x":0,"x":1})", "1.", "-01", "2e", "1e500",
                       "null x", R"("\x")", R"("\ud800")", R"("\udc00")", R"("\ud800\u0061")",
                       "\"\xc0\x80\"", "\"\xed\xa0\x80\"", "\"\xf4\x90\x80\x80\"", "\"\n\""})
        rejects([&] { json::parse(input); });
    rejects([] { json::parse(std::string(80, '[') + "0" + std::string(80, ']')); });
    rejects([] { json::quote("\xe2\x98"); });
}

const std::string status = "HTTP/1.1 200 OK\r\n";
const std::string token = "data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}]}\n\n";
const std::string done = "data: [DONE]\n\n";
const std::string body = token + done;
const std::string chunk_header = status + "tRansfer-ENCODING: CHUNKED\r\n\r\n";

std::string fixed(const std::string& payload) {
    return status + "Content-Type: text/event-stream; charset=UTF-8\r\nContent-Length:\t" +
           std::to_string(payload.size()) + " \r\n\r\n" + payload;
}

void split_all(const std::string& wire) {
    // Every two-read partition, including empty first and last reads.
    for (std::size_t i = 0; i <= wire.size(); ++i) {
        std::vector<Token> tokens;
        Response parser(tokens);
        parser.feed(std::string_view(wire).substr(0, i), 7ms);
        parser.feed(std::string_view(wire).substr(i), 12ms);
        CHECK(parser.complete());
        parser.eof();
        CHECK(tokens.size() == 1 && tokens.front().text == "A");
    }
    std::vector<Token> tokens;
    Response parser(tokens);
    std::size_t count = 0;
    for (const char c : wire) parser.feed({&c, 1}, Nanoseconds(++count));
    CHECK(parser.complete() && tokens.size() == 1);
    if (const auto pos = wire.find(token); pos != wire.npos)
        CHECK(tokens[0].offset == Nanoseconds(pos + token.size()));
}

void chunked_test() {
    auto wire = chunk_header;
    for (const auto c : body) wire += "1;part=ok\r\n"s + c + "\r\n";
    split_all(wire + "0\r\nX-End: yes\r\n\r\n");
    std::vector<Token> tokens;
    Response parser(tokens);
    parser.feed(chunk_header + "A\r\n" + body.substr(0, 10) + "\r\n", 1ms);
    CHECK(!parser.complete() && tokens.empty());
    const auto rest = body.substr(10);
    std::ostringstream size;
    size << std::hex << rest.size();
    parser.feed(size.str() + "\r\n" + rest + "\r\n0\r\n", 9ms);
    CHECK(!parser.complete() && tokens.size() == 1 && tokens[0].offset == 9ms);
    parser.feed("\r\n", 10ms);
    CHECK(parser.complete());
}

void length_test() {
    split_all(fixed(body));
    std::vector<Token> tokens;
    Response parser(tokens);
    parser.feed(status + "Connection: close\r\n\r\n" + body, 3ms);
    CHECK(!parser.complete());
    parser.eof();
    CHECK(parser.complete() && tokens.size() == 1 && tokens[0].offset == 3ms);
}

void bad_http_test() {
    auto bad = [](const std::string& wire) {
        rejects([&] {
            std::vector<Token> tokens;
            Response parser(tokens);
            parser.feed(wire, 1ms);
            parser.eof();
        });
    };
    bad("HTTP/1.1 429 Too Many Requests\r\n\r\n" + body);
    bad("HTTP/1.1 2000 OK\r\n\r\n" + body);
    bad("HTTP/1.1 200 OK\n\n" + body);
    for (auto field : {" X: y", "bad field", "Content-Length: 0", "Content-Length: -5",
                       "Content-Length: 42x", "Content-Length: 999999999999999999999",
                       "Content-Encoding: gzip", "Content-Type: application/json",
                       "Transfer-Encoding: identity", "Transfer-Encoding: chunked\r\nContent-Length: 5",
                       "Content-Length: 1\r\nContent-Length: 1"})
        bad(status + field + "\r\n\r\n" + body);
    bad(status + "X: " + std::string(8200, 'z') + "\r\n\r\n" + body);
    bad(fixed(body) + "x");
    bad(fixed(body + "x").substr(0, fixed(body + "x").size() - 1)); // DONE, short body
    bad(fixed(token));
    bad(fixed(done));
    bad(chunk_header + "Z\r\n");
    bad(chunk_header + "100000000\r\n");
    bad(chunk_header + "1\r\nxX\r\n");
    std::ostringstream encoded;
    encoded << chunk_header << std::hex << body.size() << "\r\n" << body << "\r\n";
    bad(encoded.str());
    bad(encoded.str() + "0\r\n");
    bad(encoded.str() + "0\r\nContent-Length: 1\r\n\r\n");
}

void sse_test() {
    std::vector<Token> tokens;
    Events parser(tokens);
    const std::string preamble = "\xef\xbb\xbf: ping\r\nid: 7\r\nevent: message\r\n"
        "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\r\n\r\n"
        "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\r\r";
    parser.feed(preamble, 1ms);
    CHECK(tokens.empty());
    const std::string frame =
        "data:{\"choices\":[\r\ndata: {\"delta\":{\"content\":\"\\u2603\\n\\\"\\\\\\u0000\"}},"
        "{\"delta\":{\"content\":\"ignored\"}}]}\r\n";
    for (const char c : frame) parser.feed({&c, 1}, 2ms);
    CHECK(tokens.empty());
    parser.feed("\r", 3ms);
    parser.feed("\n", 4ms);
    CHECK(tokens.size() == 1 && tokens[0].offset == 3ms);
    CHECK(tokens[0].text == "\xe2\x98\x83\n\"\\\0"s);
    parser.feed(token + token + "data: {\"choices\":[],\"usage\":{}}\n\n", 5ms);
    parser.feed("data:[DO", 6ms);
    parser.feed("NE]\n\n: ping\n\n", 7ms);
    parser.finish();
    CHECK(tokens.size() == 3 && tokens[1].offset == 5ms && tokens[2].offset == 5ms);
}

void bad_sse_test() {
    for (auto payload : {"{", "null", "{}", R"({"error":{"message":"bad"}})",
                         R"({"choices":[{}]})", R"({"choices":[{"delta":{"content":0}}]})",
                         R"({"choices":[{"delta":{"content":"\ud800"}}]})", "[DO]"}) {
        rejects([&] {
            std::vector<Token> tokens;
            Events parser(tokens);
            parser.feed(token + "data: " + payload + "\n\n" + done, 1ms);
            parser.finish();
        });
    }
    for (const auto& payload : {token, done, body + token, body + done, token + "data: [DONE]\n",
                                std::string(1024 * 1024 + 1, 'a') + "\n\n" + body}) {
        rejects([&] {
            std::vector<Token> tokens;
            Events parser(tokens);
            parser.feed(payload, 1ms);
            parser.finish();
        });
    }
}

void metrics_test() {
    Batch batch;
    batch.elapsed = 2s;
    for (int i = 100; i > 0; --i) {
        Stream s;
        s.tokens = {{"a", i * 1ms}, {"b", i * 2ms}, {"c", i * 5ms}};
        s.client_cpu = 1200ns;
        batch.streams.push_back(s);
    }
    const auto m = summarize(batch);
    CHECK(m.requests == 100 && m.completed == 100 && m.tokens == 300);
    CHECK(m.ttft.samples == 100 && m.ttft.p50_ms == 50 && m.ttft.p99_ms == 99);
    CHECK(m.tpot.samples == 100 && m.tpot.p50_ms == 100 && m.tpot.p99_ms == 198);
    CHECK(m.itl.samples == 200 && m.itl.p50_ms == 75 && m.itl.p99_ms == 294);
    CHECK(m.requests_per_second == 50 && m.tokens_per_second == 150 && nearly_equal(m.client_cpu_us, 1.2));

    Stream single, failed;
    single.tokens = {{"one", 42ns}};
    failed.tokens = {{"partial", 100ms}, {"partial", 500ms}};
    failed.error = "truncated";
    const auto one = summarize({{single, failed}, 1s});
    CHECK(one.ttft.samples == 1 && nearly_equal(*one.ttft.p99_ms, 0.000042));
    CHECK(!one.tpot.p50_ms && !one.itl.p99_ms && one.completed == 1 && one.tokens == 1);
    CHECK(!summarize({}).ttft.p50_ms);
    Stream grouped;
    grouped.tokens = {{"a", 0ns}, {"b", 0ns}, {"c", 1ns}, {"d", 1ns}};
    const auto fine = summarize({{grouped}, 1ms});
    CHECK(fine.itl.p50_ms == 0 && nearly_equal(*fine.tpot.p50_ms, 0.000001 / 3));
}

Client loopback(const MockServer& server, Milliseconds timeout = 5s) {
    Request request;
    request.url = server.url();
    request.model = "test \"model\"";
    request.prompt = "a\n\tb\\\xe2\x98\x83";
    request.timeout = timeout;
    return Client(request);
}

void solo_test() {
    MockServer server({5, 8ms, false});
    const auto s = loopback(server).stream();
    CHECK(s.ok() && s.tokens.size() == 5 && server.requests() == 1);
    CHECK(s.tokens[0].text == "Hello" && s.tokens[1].text == " \"stream\"\n");
    CHECK(s.tokens[2].text == " \xe2\x98\x83" && s.tokens[4].text == " 4");
    CHECK(s.tokens[0].offset > 0ns && s.elapsed >= s.tokens.back().offset && s.elapsed >= 30ms);
    std::vector<Nanoseconds> intervals;
    for (std::size_t i = 1; i < s.tokens.size(); ++i) {
        CHECK(s.tokens[i].offset >= s.tokens[i - 1].offset);
        intervals.push_back(s.tokens[i].offset - s.tokens[i - 1].offset);
    }
    std::sort(intervals.begin(), intervals.end());
    const auto m = summarize({{s}, s.elapsed});
    auto to_ms = [](Nanoseconds ns) { return static_cast<double>(ns.count()) / 1e6; };
    CHECK(nearly_equal(*m.ttft.p50_ms, to_ms(s.tokens[0].offset)));
    CHECK(nearly_equal(*m.tpot.p99_ms, to_ms(s.tokens[4].offset - s.tokens[0].offset) / 4));
    CHECK(nearly_equal(*m.itl.p50_ms, to_ms(intervals[1])) && nearly_equal(*m.itl.p99_ms, to_ms(intervals[3])));
}

void parity_test() {
    MockServer server({6, 1ms, true});
    const auto r = verify(loopback(server));
    CHECK(r.passed() && r.repeat_equal() && r.batch_equal());
    CHECK(r.concurrency == 4 && r.batch.streams.size() == 4 && server.requests() == 6);
    const auto m = summarize(r.batch);
    CHECK(m.completed == 4 && m.tokens == 24 && m.itl.samples == 20);
    CHECK(r.summary().starts_with("PASS"));
}

void divergence_test() {
    for (const auto index : {2u, 3u}) {
        MockServer server({5, 0ms, true, Fault::mismatch, index});
        const auto r = verify(loopback(server));
        CHECK(!r.passed() && r.repeat_equal() == (index == 3) && r.batch_equal() == (index == 2));
        CHECK(summarize(r.batch).completed == 4);
        CHECK(r.summary().find("differs at token 2") != std::string::npos);
        const auto doc = json::parse(r.json());
        CHECK(!doc.at("passed").as<bool>());
        CHECK(doc.at("repeat_equal").as<bool>() == r.repeat_equal());
        CHECK(doc.at("batch_equal").as<bool>() == r.batch_equal());
        if (index == 2) CHECK(doc.at("repeat").at("first_mismatch").as<double>() == 2);
    }
    // Equal concatenation with different token boundaries must fail.
    Report r;
    r.solo.tokens = {{"ab", 1ns}, {"c", 2ns}};
    r.repeat.tokens = {{"a", 1ns}, {"bc", 2ns}};
    CHECK(!r.repeat_equal());
    r.repeat = r.solo;
    r.repeat.tokens.pop_back();
    CHECK(!r.repeat_equal());
    r.repeat = r.solo;
    r.solo.tokens[0].text = "a\0x"s;
    r.repeat.tokens[0].text = "a\0y"s;
    CHECK(!r.repeat_equal());
}

void disconnect_test() {
    for (const bool chunked : {true, false}) {
        MockServer server({8, 0ms, chunked, Fault::disconnect, 3});
        const auto r = verify(loopback(server));
        CHECK(!r.passed() && r.repeat_equal() && !r.batch_equal());
        const auto m = summarize(r.batch);
        CHECK(m.completed == 3 && m.tokens == 24 && m.ttft.samples == 3);
        const auto bad = std::find_if(r.batch.streams.begin(), r.batch.streams.end(),
                                      [](const Stream& s) { return !s.ok(); });
        CHECK(bad != r.batch.streams.end() && !bad->error.empty() && bad->tokens.size() == 4);
        CHECK(!json::parse(r.json()).at("passed").as<bool>());
    }
    CHECK(net::open_sockets() == 0);
    MockServer server({4, 0ms, true, Fault::disconnect, 0});
    auto client = loopback(server);
    const auto r = verify(client, 16, 5);
    CHECK(!r.passed() && !r.solo.ok() && !r.repeat_equal() && !r.batch_equal());
    CHECK(summarize(r.batch).completed == 0);
    CHECK(server.requests() == 82);
    // While the server is live only its listener may remain after the last handler exits.
    for (int i = 0; i < 200 && net::open_sockets() > 1; ++i) std::this_thread::sleep_for(1ms);
    CHECK(net::open_sockets() == 1);
}

void burst_test() {
    MockServer server({12, 0ms, true});
    const auto client = loopback(server);
    for (std::size_t c = 1; c <= max_concurrency; ++c) {
        const auto r = verify(client, c, c == 16 ? 8 : 1);
        CHECK(r.passed() && r.concurrency == c);
        const auto m = summarize(r.batch);
        CHECK(m.completed == (c == 16 ? 128 : c) && m.tokens == 12 * m.completed);
        CHECK(m.requests_per_second > 0 && m.tokens_per_second > 0);
    }
    CHECK(server.requests() == 280);
}

void simultaneous_test() {
    unsigned short port{};
    auto listener = net::Socket::listen_loopback(port);
    const std::string authority = "127.0.0.1:" + std::to_string(port);
    Request request;
    request.url = "http://" + authority + "/v1/chat/completions?test=1";
    request.model = "model";
    request.prompt = "quoted \"message\"\nline";
    request.max_tokens = 17;
    request.timeout = 5s;
    const Client client(request);
    auto run = std::async(std::launch::async, [&] { return client.batch(16); });

    // Withhold every response until every complete POST is present concurrently.
    std::vector<net::Socket> peers;
    const auto deadline = net::Clock::now() + 4s;
    for (int i = 0; i < 16; ++i) {
        auto peer = listener.accept(deadline);
        CHECK(peer.has_value());
        std::string wire;
        std::array<char, 512> bytes;
        auto read = [&] {
            const auto n = peer->receive(bytes, deadline);
            CHECK(n > 0);
            wire.append(bytes.data(), n);
        };
        while (wire.find("\r\n\r\n") == wire.npos) read();
        CHECK(wire.starts_with("POST /v1/chat/completions?test=1 HTTP/1.1\r\n"));
        CHECK(wire.find("Host: " + authority + "\r\n") != wire.npos);
        CHECK(wire.find("Accept: text/event-stream\r\n") != wire.npos);
        const std::string field = "\r\nContent-Length: ";
        CHECK(wire.find(field) != wire.npos);
        const auto length = std::stoul(wire.substr(wire.find(field) + field.size()));
        const auto start = wire.find("\r\n\r\n") + 4;
        while (wire.size() < start + length) read();
        CHECK(wire.size() == start + length);
        const auto doc = json::parse(wire.substr(start));
        CHECK(doc.at("messages").as<Array>().at(0).at("content").as<std::string>() == request.prompt);
        CHECK(doc.at("temperature").as<double>() == 0 && doc.at("stream").as<bool>());
        CHECK(doc.at("max_tokens").as<double>() == 17 && doc.at("model").as<std::string>() == request.model);
        peers.push_back(std::move(*peer));
    }
    CHECK(net::open_sockets() == 33);
    for (auto& peer : peers) peer.send_all(fixed(body), deadline);
    const auto batch = run.get();
    CHECK(summarize(batch).completed == 16);
    CHECK(net::open_sockets() == 17); // Client honored Content-Length without waiting for EOF.
}

void report_test() {
    MockServer server({1, 0ms, false});
    auto r = verify(loopback(server), 3, 2);
    const auto doc = json::parse(r.json());
    CHECK(doc.at("passed").as<bool>() && doc.at("temperature").as<double>() == 0);
    CHECK(doc.at("concurrency").as<double>() == 3 && doc.at("batches").as<double>() == 2);
    const auto& m = doc.at("metrics");
    CHECK(m.at("tokens").as<double>() == 6 && m.at("completed").as<double>() == 6);
    CHECK(m.at("ttft_ms").at("samples").as<double>() == 6);
    CHECK(m.at("ttft_ms").at("p50").as<double>() == summarize(r.batch).ttft.p50_ms);
    CHECK(m.at("itl_ms").at("p50").is_null() && m.at("tpot_ms").at("p99").is_null());
    const auto& streams = doc.at("batch").as<Array>();
    CHECK(streams.size() == 6 && streams[0].at("token_offsets_ns").as<Array>().size() == 1);
    CHECK(streams[0].at("error").is_null() && streams[0].at("matches_solo").as<bool>());
    r.solo.error = "error \"detail\"\n\\";
    const auto failed = json::parse(r.json());
    CHECK(!failed.at("passed").as<bool>() && !failed.at("batch_equal").as<bool>());
    CHECK(failed.at("solo").at("error").as<std::string>() == r.solo.error);
}

void deadline_test() {
    MockServer server({10, 25ms, true});
    const auto s = loopback(server, 80ms).stream();
    CHECK(!s.ok() && s.error.find("deadline") != std::string::npos);
    CHECK(s.elapsed >= 70ms && s.elapsed < 2s);
}

void validation_test() {
    Request req;
    for (auto url : {"https://127.0.0.1/", "http://", "http://127.0.0.1:0/",
                     "http://127.0.0.1:65536", "http://127.0.0.1/\r\nx", "http://[::1",
                     "http://:123", "http://127.0.0.1/#a", "http://@127.0.0.1/"}) {
        req.url = url;
        rejects([&] { (void)Client(req); });
    }
    MockServer server;
    req.url = server.url();
    req.bearer = "\n";
    rejects([&] { (void)Client(req); });
    const auto client = loopback(server);
    rejects([&] { client.batch(0); });
    rejects([&] { client.batch(17); });
    rejects([&] { verify(client, 1, 0); });
    rejects([] { MockServer bad({0}); });
    CHECK(server.requests() == 0);
}

} // namespace

int main(int argc, char** argv) {
    const std::map<std::string, void(*)()> tests = {
        {"json", json_test}, {"chunked", chunked_test}, {"content_length", length_test},
        {"invalid_http", bad_http_test}, {"sse", sse_test}, {"invalid_sse", bad_sse_test},
        {"metrics", metrics_test}, {"solo", solo_test}, {"parity", parity_test},
        {"divergence", divergence_test}, {"disconnect", disconnect_test}, {"burst", burst_test},
        {"simultaneous", simultaneous_test}, {"report", report_test}, {"deadline", deadline_test}, {"validation", validation_test}
    };
    try {
        CHECK(argc == 2);
        tests.at(argv[1])();
        CHECK(loadgen::net::open_sockets() == 0);
        std::cout << argv[1] << " passed, zero open sockets\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
