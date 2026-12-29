#include "loadgen/loadgen.hpp"

#include "json.hpp"
#include "net.hpp"
#include "protocol.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <iterator>
#include <latch>
#include <stdexcept>
#include <thread>

namespace loadgen {
namespace {
using net::Clock;

struct Endpoint {
    std::string host, port, authority, target;
};

Endpoint parse_url(std::string_view url) {
    if (!url.starts_with("http://")) throw std::invalid_argument("expected an http:// URL");
    url.remove_prefix(7);
    if (url.size() > 8192 || std::any_of(url.begin(), url.end(), [](unsigned char c) {
            return c <= 32 || c >= 127 || c == '#' || c == '\\';
        })) throw std::invalid_argument("invalid URL characters");

    const auto slash = url.find_first_of("/?");
    const auto authority = url.substr(0, slash);
    if (authority.empty() || authority.find('@') != authority.npos)
        throw std::invalid_argument("expected host without userinfo");
    Endpoint ep;
    ep.authority = authority;
    ep.target = slash == url.npos ? "/" : url.substr(slash);
    if (ep.target.starts_with('?')) ep.target.insert(0, "/");

    auto rest = authority;
    if (rest.front() == '[') {
        const auto end = rest.find(']');
        if (end == rest.npos) throw std::invalid_argument("invalid IPv6 URL");
        ep.host = rest.substr(1, end - 1);
        rest.remove_prefix(end + 1);
    } else {
        ep.host = rest.substr(0, rest.find(':'));
        rest.remove_prefix(ep.host.size());
    }
    if (ep.host.empty()) throw std::invalid_argument("empty host");
    ep.port = "80";
    if (!rest.empty()) {
        if (rest.front() != ':') throw std::invalid_argument("invalid URL authority");
        rest.remove_prefix(1);
        unsigned short port{};
        const auto end = rest.data() + rest.size();
        const auto result = std::from_chars(rest.data(), end, port);
        if (result.ec != std::errc{} || result.ptr != end || port == 0)
            throw std::invalid_argument("invalid TCP port");
        ep.port = std::to_string(port);
    }
    return ep;
}

std::string wire_request(const Endpoint& ep, const Request& r) {
    if (r.model.empty() || r.max_tokens == 0 || r.timeout.count() <= 0 ||
        r.timeout > std::chrono::hours(24)) throw std::invalid_argument("invalid request parameters");
    if (std::any_of(r.bearer.begin(), r.bearer.end(), [](unsigned char c) {
            return c < 33 || c > 126;
        })) throw std::invalid_argument("invalid bearer characters");

    const auto body = "{\"model\":" + json::quote(r.model) +
        ",\"messages\":[{\"role\":\"user\",\"content\":" + json::quote(r.prompt) +
        "}],\"temperature\":0,\"stream\":true,\"max_tokens\":" + std::to_string(r.max_tokens) + "}";
    auto request = "POST " + ep.target + " HTTP/1.1\r\nHost: " + ep.authority +
        "\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nConnection: close\r\n";
    if (!r.bearer.empty()) request += "Authorization: Bearer " + r.bearer + "\r\n";
    return request + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

void check_concurrency(std::size_t c) {
    if (c == 0 || c > max_concurrency) throw std::invalid_argument("concurrency must be 1..16");
}

} // namespace

struct Client::Impl {
    std::string wire;
    std::vector<net::Address> addresses;
    Milliseconds timeout;

    Impl(const Endpoint& ep, const Request& r)
        : wire(wire_request(ep, r)), addresses(net::resolve(ep.host, ep.port)), timeout(r.timeout) {}
};

Client::Client(const Request& request)
    : impl_(std::make_shared<Impl>(parse_url(request.url), request)) {}

Stream Client::stream() const {
    Stream result;
    Response parser(result.tokens);
    std::array<char, 16384> buffer;
    const auto cpu = net::thread_cpu();
    const auto start = Clock::now();
    const auto until = start + impl_->timeout;
    try {
        auto socket = net::Socket::connect(impl_->addresses, until);
        socket.send_all(impl_->wire, until);
        while (!parser.complete()) {
            const auto n = socket.receive(buffer, until);
            const auto received = Clock::now();
            if (received > until) throw std::runtime_error("socket deadline exceeded");
            if (n == 0) parser.eof();
            else parser.feed({buffer.data(), n}, std::chrono::duration_cast<Nanoseconds>(received - start));
        }
    } catch (const std::exception& ex) {
        result.error = ex.what();
    }
    result.elapsed = std::chrono::duration_cast<Nanoseconds>(Clock::now() - start);
    result.client_cpu = net::thread_cpu() - cpu;
    return result;
}

Batch Client::batch(std::size_t concurrency) const {
    check_concurrency(concurrency);
    Batch result;
    result.streams.resize(concurrency);
    std::latch ready(static_cast<std::ptrdiff_t>(concurrency)), go(1);
    std::vector<std::jthread> workers;
    workers.reserve(concurrency);
    try {
        for (std::size_t i = 0; i < concurrency; ++i) {
            workers.emplace_back([&, i] {
                ready.count_down();
                go.wait();
                result.streams[i] = stream();
            });
        }
    } catch (...) {
        go.count_down(); // Release any created threads before their destructors join.
        throw;
    }
    ready.wait();
    const auto start = Clock::now();
    go.count_down();
    for (auto& thread : workers) thread.join();
    result.elapsed = std::chrono::duration_cast<Nanoseconds>(Clock::now() - start);
    return result;
}

Report verify(const Client& client, std::size_t concurrency, std::size_t batches) {
    check_concurrency(concurrency);
    if (!batches) throw std::invalid_argument("batch count must be positive");
    Report result;
    result.concurrency = concurrency;
    result.solo = client.stream();
    result.repeat = client.stream();
    for (std::size_t i = 0; i < batches; ++i) {
        auto wave = client.batch(concurrency);
        result.batch.elapsed += wave.elapsed;
        std::move(wave.streams.begin(), wave.streams.end(), std::back_inserter(result.batch.streams));
    }
    return result;
}

} // namespace loadgen
