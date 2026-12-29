#include "ledger/http_sse.hpp"
#include "ledger/identity_checker.hpp"
#include "ledger/mock_engine.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ledger::identity;

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void sse_basic() {
  SseParser parser;
  std::vector<SseEvent> events;
  const std::string stream = "data: {\"x\":1}\r\n\r\ndata: line one\n";
  const std::string stream2 = "data: line two\n\n: keepalive\n\ndata: [DONE]\n\n";
  for (std::size_t i = 0; i < stream.size(); ++i) {
    require(parser.feed(std::string_view(stream).substr(i, 1), events), "SSE chunk rejected");
  }
  require(parser.feed(stream2, events), "SSE second chunk rejected");
  require(parser.finish(events), "SSE finish rejected");
  require(events.size() == 3, "unexpected SSE event count");
  require(events[0].data == "{\"x\":1}", "CRLF event mismatch");
  require(events[1].data == "line one\nline two", "multiline data mismatch");
  require(events[2].done, "DONE event not recognized");
}

void sse_malformed() {
  SseParser parser;
  std::vector<SseEvent> events;
  require(!parser.feed("data: ok\ninvalid\n\n", events), "malformed SSE accepted");
  require(parser.malformed(), "malformed SSE flag missing");
  require(parser.diagnostic().find("missing") != std::string::npos, "SSE diagnostic missing");

  SseParser partial;
  require(partial.feed("data: partial", events), "partial SSE feed rejected");
  require(!partial.finish(events), "partial SSE accepted at finish");
}

void http_response() {
  HttpResponseParser parser;
  const std::string response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 11\r\n\r\nhello world";
  for (std::size_t pos = 0; pos < response.size(); pos += 3) {
    require(parser.feed(std::string_view(response).substr(pos, 3)), "HTTP chunk rejected");
  }
  require(parser.complete(), "HTTP response did not complete");
  require(parser.finish(), "HTTP finish rejected");
  require(parser.response().status_code == 200, "HTTP status mismatch");
  require(parser.response().body == "hello world", "HTTP body mismatch");

  HttpResponseParser malformed;
  require(!malformed.feed("NOPE\r\n\r\n"), "malformed HTTP accepted");
  require(malformed.diagnostic().find("status") != std::string::npos, "HTTP diagnostic missing");

  HttpResponseParser lf_response;
  require(lf_response.feed("HTTP/1.1 201 Created\nContent-Type: text/event-stream\n\nbody"),
          "LF HTTP response rejected");
  require(lf_response.finish(), "LF HTTP finish rejected");
  require(lf_response.response().status_code == 201 && lf_response.response().body == "body",
          "LF HTTP response mismatch");

  HttpResponseParser chunked_response;
  const std::string chunked =
      "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5;tag=x\r\npedia\r\n0\r\nX-Trailer: yes\r\n\r\n";
  for (std::size_t pos = 0; pos < chunked.size(); pos += 2) {
    require(chunked_response.feed(std::string_view(chunked).substr(pos, 2)),
            "chunked HTTP chunk rejected");
  }
  require(chunked_response.complete() && chunked_response.finish(), "chunked HTTP did not finish");
  require(chunked_response.response().body == "Wikipedia", "chunked HTTP body mismatch");
}

void engine_parity() {
  MockEngine engine;
  const Generation solo = engine.generate_solo("parity prompt", 32);
  const std::vector<std::string> prompts{"a", "parity prompt", "c", "d"};
  const auto batch = engine.generate_batch(prompts, 32);
  require(batch.size() == 4, "batch size mismatch");
  require(batch[1].tokens.size() == solo.tokens.size(), "batch token count mismatch");
  for (std::size_t i = 0; i < solo.tokens.size(); ++i) {
    require(batch[1].tokens[i].id == solo.tokens[i].id, "solo and batch id mismatch");
    require(batch[1].tokens[i].text == solo.tokens[i].text, "solo and batch text mismatch");
  }
}

void engine_faults() {
  FaultConfig batch_fault;
  batch_fault.batch_order_perturbation = true;
  MockEngine batch_engine(batch_fault);
  const auto expected = batch_engine.generate_solo("fault", 8);
  const auto actual = batch_engine.generate_batch({"fault", "b", "c", "d"}, 8)[0];
  require(expected.tokens[0].id != actual.tokens[0].id, "batch fault did not perturb");

  FaultConfig leak_fault;
  leak_fault.state_leak_after_batch = true;
  MockEngine leak_engine(leak_fault);
  const auto before = leak_engine.generate_solo("leak", 8);
  (void)leak_engine.generate_batch({"1", "2", "3", "4"}, 8);
  const auto after = leak_engine.generate_solo("leak", 8);
  require(before.tokens[0].id != after.tokens[0].id, "state leak fault did not perturb");
}

void identity_gates() {
  MockEngine engine;
  IdentityChecker checker(engine);
  const IdentityReport report = checker.run();
  require(report.passed, "default identity report failed");
  require(report.gates.size() == 4, "gate count mismatch");
  require(report.to_json().find("SoloVsBatchC4") != std::string::npos, "JSON gate missing");
  require(report.gates[0].digest ==
              "14ccb1523afeeba743e404e17c02dcfed881852ce8d49d9ca7ba4deb7ca13aae",
          "SHA-256 transcript parity mismatch");
}

void identity_fault_diagnostics() {
  FaultConfig faults;
  faults.batch_order_perturbation = true;
  faults.state_leak_after_batch = true;
  MockEngine engine(faults);
  const IdentityReport report = IdentityChecker(engine).run();
  require(!report.passed, "faulted report unexpectedly passed");
  require(report.gates[1].first_divergence != static_cast<std::size_t>(-1),
          "batch divergence index missing");
  require(report.gates[2].first_divergence != static_cast<std::size_t>(-1),
          "lifecycle divergence index missing");
  require(report.gates[1].digest.size() == 64, "digest length mismatch");
}

void snapshot_roundtrip() {
  const std::string path = "identity_snapshot_test.json";
  MockEngine engine;
  const IdentityReport report = IdentityChecker(engine).run();
  std::string diagnostic;
  require(IdentityChecker::save_ref(path, report, &diagnostic), diagnostic);
  require(IdentityChecker::compare_ref(path, report, &diagnostic), diagnostic);
  {
    std::ifstream source(path, std::ios::binary);
    const std::string original((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    source.close();
    std::string altered = original;
    const std::size_t marker = altered.find("14ccb1");
    require(marker != std::string::npos, "snapshot digest marker missing");
    altered[marker] = altered[marker] == '4' ? '5' : '4';
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << altered;
    output.close();
    require(!IdentityChecker::compare_ref(path, report, &diagnostic),
            "tampered snapshot unexpectedly matched");
  }
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "snapshot was not created");
  input.close();
  std::remove(path.c_str());
}

void hot_path_capacity() {
  SseParser parser;
  std::vector<SseEvent> events;
  std::string warmup = "data: ";
  warmup.append(2048, 'x');
  warmup += "\n\n";
  require(parser.feed(warmup, events), "warmup parser feed failed");
  const std::size_t capacity = parser.buffered_capacity();
  for (int i = 0; i < 32; ++i) {
    events.clear();
    require(parser.feed("data: stable\n\n", events), "hot path parser feed failed");
    require(parser.buffered_capacity() == capacity, "hot path buffer grew");
  }
}

int run_case(const std::string& name) {
  if (name == "sse_basic") sse_basic();
  else if (name == "sse_malformed") sse_malformed();
  else if (name == "http_response") http_response();
  else if (name == "engine_parity") engine_parity();
  else if (name == "engine_faults") engine_faults();
  else if (name == "identity_gates") identity_gates();
  else if (name == "identity_fault_diagnostics") identity_fault_diagnostics();
  else if (name == "snapshot_roundtrip") snapshot_roundtrip();
  else if (name == "hot_path_capacity") hot_path_capacity();
  else throw std::runtime_error("unknown test case");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("expected one test case");
    return run_case(argv[1]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
