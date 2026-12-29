#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace loadgen {

using Nanoseconds = std::chrono::nanoseconds;
using Milliseconds = std::chrono::milliseconds;
inline constexpr std::size_t max_concurrency = 16;

struct Request {
    std::string url;
    std::string model = "mock";
    std::string prompt = "Count to five.";
    unsigned max_tokens = 64;
    Milliseconds timeout{30000};
    std::string bearer;
};

struct Token {
    std::string text;
    Nanoseconds offset;
};

struct Stream {
    std::vector<Token> tokens;
    Nanoseconds elapsed{};
    Nanoseconds client_cpu{};
    std::string error;
    bool ok() const { return error.empty() && !tokens.empty(); }
};

struct Batch {
    std::vector<Stream> streams;
    Nanoseconds elapsed{};
};

class Client {
public:
    explicit Client(const Request& request);
    Stream stream() const;
    Batch batch(std::size_t concurrency) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

struct Distribution {
    std::size_t samples{};
    std::optional<double> p50_ms;
    std::optional<double> p99_ms;
};

struct Metrics {
    Distribution ttft, tpot, itl;
    std::size_t requests{}, completed{}, tokens{};
    double requests_per_second{}, tokens_per_second{}, client_cpu_us{};
};

Metrics summarize(const Batch& batch);

struct Report {
    Stream solo, repeat;
    Batch batch;
    std::size_t concurrency{};
    bool repeat_equal() const;
    bool batch_equal() const;
    bool passed() const { return repeat_equal() && batch_equal(); }
    std::string json() const;
    std::string summary() const;
};

Report verify(const Client& client, std::size_t concurrency = 4, std::size_t batches = 1);

enum class Fault { none, mismatch, disconnect };
struct MockConfig {
    std::size_t tokens = 8;
    Milliseconds delay{0};
    bool chunked = false;
    Fault fault = Fault::none;
    std::size_t fault_request = 3; // One-based connection index. Zero selects every request.
};

class MockServer {
public:
    explicit MockServer(MockConfig config = {});
    ~MockServer();
    std::string url() const;
    std::size_t requests() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace loadgen
