#include "loadgen/loadgen.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace loadgen;

constexpr auto help = R"(Usage
  loadgen [--mock | --url http://HOST:PORT/v1/chat/completions] [options]

Runs Solo, Repeat-Solo, then concurrent batches with temperature 0.
With no URL, runs the built-in loopback mock.

  -c, --concurrency N   Streams per batch, 1..16 (default 4)
  --batches N           Number of measured batches (default 1)
  --model NAME          Chat model (default mock)
  --prompt TEXT         User message (default Count to five.)
  --max-tokens N        Request generation limit (default 64)
  --timeout-ms N        Total network deadline per request (default 30000)
  --bearer-stdin        Read one bearer line from stdin for a trusted HTTP endpoint
  --json FILE           Write JSON, or use - for stdout with summary on stderr

Mock options
  --tokens N            Tokens per response (default 8)
  --delay-ms N          Delay between tokens (default 0)
  --chunked             Use chunked encoding instead of Content-Length
  --fault MODE          mismatch, repeat-mismatch or disconnect

Exit codes are 0 for pass, 1 for verification failure, 2 for setup or output errors.
)";

unsigned numeric(std::string_view name, std::string_view text, unsigned lo, unsigned hi) {
    unsigned n{};
    const auto end = text.data() + text.size();
    auto r = std::from_chars(text.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < lo || n > hi)
        throw std::invalid_argument(std::string(name) + " must be " + std::to_string(lo) +
                                    ".." + std::to_string(hi));
    return n;
}

int run(int argc, char** argv) {
    Request request;
    MockConfig config;
    std::size_t concurrency = 4, batches = 1;
    bool mock_option = false, read_bearer = false;
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string_view opt(argv[i]);
        auto value = [&]() -> std::string_view {
            if (++i >= argc || !argv[i][0]) throw std::invalid_argument("missing option value");
            return argv[i];
        };
        if (opt == "-h" || opt == "--help") { std::cout << help; return 0; }
        if (opt == "--url") request.url = value();
        else if (opt == "--model") request.model = value();
        else if (opt == "--prompt") request.prompt = value();
        else if (opt == "--max-tokens") request.max_tokens = numeric(opt, value(), 1, 1000000);
        else if (opt == "--timeout-ms") request.timeout = Milliseconds(numeric(opt, value(), 1, 86400000));
        else if (opt == "--bearer-stdin") read_bearer = true;
        else if (opt == "-c" || opt == "--concurrency") concurrency = numeric(opt, value(), 1, max_concurrency);
        else if (opt == "--batches") batches = numeric(opt, value(), 1, 10000);
        else if (opt == "--json") path = value();
        else {
            mock_option = true;
            if (opt == "--mock") continue;
            if (opt == "--chunked") config.chunked = true;
            else if (opt == "--tokens") config.tokens = numeric(opt, value(), 1, 65536);
            else if (opt == "--delay-ms") config.delay = Milliseconds(numeric(opt, value(), 0, 3600000));
            else if (opt == "--fault") {
                const auto mode = value();
                config.fault_request = mode == "repeat-mismatch" ? 2 : 3;
                if (mode == "mismatch" || mode == "repeat-mismatch") config.fault = Fault::mismatch;
                else if (mode == "disconnect") config.fault = Fault::disconnect;
                else throw std::invalid_argument("unknown fault mode");
            } else throw std::invalid_argument("unknown option (see --help)");
        }
    }

    std::unique_ptr<MockServer> mock;
    if (request.url.empty()) {
        if (read_bearer) throw std::invalid_argument("--bearer-stdin requires --url");
        mock = std::make_unique<MockServer>(config);
        request.url = mock->url();
    } else if (mock_option) throw std::invalid_argument("mock options cannot be used with --url");
    if (read_bearer && (!std::getline(std::cin, request.bearer) || request.bearer.empty()))
        throw std::invalid_argument("missing bearer line");

    const auto report = verify(Client(request), concurrency, batches);
    auto& summary = path == "-" ? std::cerr : std::cout;
    if (mock) summary << "Loopback mock\n";
    summary << report.summary();
    if (path == "-") {
        std::cout << report.json() << '\n' << std::flush;
        if (!std::cout) throw std::runtime_error("cannot write JSON to stdout");
    } else if (!path.empty()) {
        std::ofstream file(path, std::ios::binary);
        file << report.json() << '\n';
        file.close();
        if (!file) throw std::runtime_error("cannot write JSON file");
    }
    return report.passed() ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& ex) {
        std::cerr << "loadgen error - " << ex.what() << '\n';
        return 2;
    }
}
