#include "loadgen/loadgen.hpp"

#include "json.hpp"
#include "net.hpp"
#include "protocol.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace loadgen {
namespace {
using namespace std::chrono_literals;

void read_request(const net::Socket& socket) {
    const auto until = net::Clock::now() + 2s;
    std::string received;
    auto read_more = [&] {
        std::array<char, 4096> bytes;
        const auto n = socket.receive(bytes, until);
        if (!n) throw std::runtime_error("unexpected request EOF");
        received.append(bytes.data(), n);
    };
    std::size_t end;
    while ((end = received.find("\r\n\r\n")) == received.npos) {
        if (received.size() > 65536) throw std::runtime_error("request headers too large");
        read_more();
    }
    std::size_t length = 0;
    {
        auto lines = std::string_view(received).substr(0, end + 2);
        const auto line_end = lines.find("\r\n");
        const auto request = lines.substr(0, line_end);
        if (!request.starts_with("POST /") || !request.ends_with(" HTTP/1.1"))
            throw std::runtime_error("expected HTTP/1.1 POST");
        lines.remove_prefix(line_end + 2);
        while (!lines.empty()) {
            const auto split = lines.find("\r\n");
            const auto [name, value] = header_field(lines.substr(0, split));
            if (name == "content-length") {
                if (length) throw std::runtime_error("duplicate length");
                length = parse_size(value);
            }
            if (name == "transfer-encoding") throw std::runtime_error("unexpected transfer encoding");
            lines.remove_prefix(split + 2);
        }
    }
    if (!length || length > 1024 * 1024) throw std::runtime_error("invalid request length");
    while (received.size() < end + 4 + length) read_more();
    const auto root = json::parse(std::string_view(received).substr(end + 4, length));
    const auto& messages = root.at("messages").as<json::Value::Array>();
    if (root.at("temperature").as<double>() != 0 || !root.at("stream").as<bool>() ||
        root.at("model").as<std::string>().empty() || messages.size() != 1 ||
        messages[0].at("role").as<std::string>() != "user" ||
        root.at("max_tokens").as<double>() <= 0) throw std::runtime_error("invalid chat request");
    (void)messages[0].at("content").as<std::string>();
}

std::string chunk(std::string_view bytes) {
    std::array<char, 32> hex{};
    const auto end = std::to_chars(hex.data(), hex.data() + hex.size(), bytes.size(), 16).ptr;
    return std::string(hex.data(), end) + "\r\n" + std::string(bytes) + "\r\n";
}

struct Reply {
    std::string header, suffix;
    std::vector<std::string> frames;

    Reply(const MockConfig& config, bool mismatch) {
        header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                 "Connection: close\r\n";
        suffix = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                 "data: [DONE]\n\n";
        std::size_t length = suffix.size();
        for (std::size_t i = 0; i < config.tokens; ++i) {
            std::string token = i == 0 ? "Hello" : " " + std::to_string(i);
            if (i == 1) token = " \"stream\"\n";
            if (i == 2) token = " \xe2\x98\x83";
            if (mismatch && i == config.tokens / 2) token += "!";
            auto frame = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":" +
                         json::quote(token) + "}}]}\n\n";
            length += frame.size();
            frames.emplace_back(config.chunked ? chunk(frame) : std::move(frame));
        }
        if (config.chunked) {
            header += "Transfer-Encoding: chunked\r\n\r\n";
            suffix = chunk(suffix) + "0\r\n\r\n";
        } else {
            header += "Content-Length: " + std::to_string(length) + "\r\n\r\n";
        }
    }
};

} // namespace

struct MockServer::Impl {
    MockConfig config;
    unsigned short port{};
    net::Socket listener;
    Reply normal, changed;
    std::atomic_size_t count{};
    std::mutex accept_mutex, delay_mutex;
    std::condition_variable_any pause;
    std::vector<std::jthread> workers;

    explicit Impl(MockConfig cfg)
        : config(cfg), listener(net::Socket::listen_loopback(port)),
          normal(cfg, false), changed(cfg, true) {
        for (std::size_t i = 0; i < max_concurrency; ++i)
            workers.emplace_back([this](std::stop_token stop) { worker(stop); });
    }

    ~Impl() {
        for (auto& thread : workers) thread.request_stop();
        // workers is destroyed first, joining all handlers before the listener closes.
    }

    void worker(std::stop_token stop) {
        while (!stop.stop_requested()) {
            try {
                std::unique_lock lock(accept_mutex);
                if (stop.stop_requested()) return;
                auto client = listener.accept(net::Clock::now() + 20ms);
                if (!client) continue;
                const auto index = ++count;
                lock.unlock();
                read_request(*client);
                const auto fault = config.fault_request == 0 || config.fault_request == index
                                     ? config.fault : Fault::none;
                respond(*client, stop, fault);
            } catch (const std::exception&) {
                // A timed-out client can leave during any read or write. Close only its socket.
            }
        }
    }

    void respond(const net::Socket& client, std::stop_token stop, Fault fault) {
        const auto& reply = fault == Fault::mismatch ? changed : normal;
        auto send = [&](std::string_view bytes) { client.send_all(bytes, net::Clock::now() + 2s); };
        send(reply.header);
        for (std::size_t i = 0; i < reply.frames.size(); ++i) {
            if (i && config.delay.count()) {
                std::unique_lock lock(delay_mutex);
                pause.wait_for(lock, stop, config.delay, [] { return false; });
            }
            if (stop.stop_requested()) return;
            send(reply.frames[i]);
            if (fault == Fault::disconnect && i + 1 == (config.tokens + 1) / 2) return;
        }
        send(reply.suffix);
    }
};

MockServer::MockServer(MockConfig config) {
    if (!config.tokens || config.tokens > 65536 || config.delay.count() < 0 ||
        config.delay > std::chrono::hours(1)) throw std::invalid_argument("invalid mock configuration");
    impl_ = std::make_unique<Impl>(config);
}

MockServer::~MockServer() = default;

std::string MockServer::url() const {
    return "http://127.0.0.1:" + std::to_string(impl_->port) + "/v1/chat/completions";
}

std::size_t MockServer::requests() const { return impl_->count.load(); }

} // namespace loadgen
