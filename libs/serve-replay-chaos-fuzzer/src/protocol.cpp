#include "chaos/protocol.hpp"

#include <charconv>
#include <cstring>
#include <stdexcept>

namespace chaos::wire {
namespace {

void append(Message& buffer, std::string_view text) {
    if (text.size() > buffer.bytes.size() - buffer.length) {
        throw std::length_error("message overflow");
    }
    std::memcpy(buffer.bytes.data() + buffer.length, text.data(), text.size());
    buffer.length += text.size();
}

void number(Message& buffer, std::uint32_t value) {
    auto* first = buffer.bytes.data();
    const auto result = std::to_chars(first + buffer.length, first + buffer.bytes.size(), value);
    if (result.ec != std::errc{}) {
        throw std::length_error("number overflow");
    }
    buffer.length = static_cast<std::size_t>(result.ptr - first);
}

bool consume(std::string_view& input, std::string_view prefix) noexcept {
    if (!input.starts_with(prefix)) {
        return false;
    }
    input.remove_prefix(prefix.size());
    return true;
}

bool integer(std::string_view& input, std::uint32_t& value) noexcept {
    if (input.empty()) {
        return false;
    }
    const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    const auto count = static_cast<std::size_t>(result.ptr - input.data());
    if (result.ec != std::errc{} || (count > 1 && input.front() == '0')) {
        return false;
    }
    input.remove_prefix(count);
    return true;
}

} // namespace

Message request(const Event& event) {
    const bool bad_json = event.kind == Kind::bad_json;
    const bool bad_http = event.kind == Kind::bad_http;
    Message body;
    append(body, "{\"id\":");
    number(body, event.id);
    append(body, bad_json && event.mutation == 1 ? ",tokens:" : ",\"tokens\":");
    number(body, event.tokens);
    if (!bad_json || event.mutation != 0) {
        append(body, bad_json && event.mutation == 2 ? ",}" : "}");
    }

    Message result;
    append(result, bad_http && event.mutation == 0 ?
        "POST /infer HTP/1.1\r\n" : "POST /infer HTTP/1.1\r\n");
    append(result, "Content-Length: ");
    number(result, static_cast<std::uint32_t>(body.length) + (bad_http && event.mutation == 1 ? 1U : 0U));
    append(result, bad_http && event.mutation == 2 ? "\r\n" : "\r\n\r\n");
    append(result, body.view());
    return result;
}

Status parse_request(std::string_view bytes, Request& out) noexcept {
    std::uint32_t length = 0;
    if (!consume(bytes, "POST /infer HTTP/1.1\r\nContent-Length: ") ||
        !integer(bytes, length) || !consume(bytes, "\r\n\r\n") || length != bytes.size()) {
        return Status::bad_http;
    }
    Request parsed;
    if (!consume(bytes, "{\"id\":") || !integer(bytes, parsed.id) || parsed.id == 0 ||
        !consume(bytes, ",\"tokens\":") || !integer(bytes, parsed.tokens) ||
        (parsed.tokens != tiny_tokens && parsed.tokens != huge_tokens) || bytes != "}") {
        return Status::bad_json;
    }
    out = parsed;
    return Status::ok;
}

Message data(Frame frame, bool malformed, std::uint32_t mutation) {
    Message result;
    append(result, malformed && mutation == 0 ? "data " : "data: ");
    append(result, "{\"id\":");
    number(result, frame.id);
    append(result, ",\"seq\":");
    number(result, frame.sequence);
    append(result, malformed && mutation == 1 ? ",\"token\"" : ",\"token\":");
    number(result, frame.token);
    append(result, malformed && mutation == 2 ? "}\n" : "}\n\n");
    return result;
}

Status parse_data(std::string_view bytes, Frame& out) noexcept {
    if (bytes == done) {
        out = {};
        return Status::ok;
    }
    Frame parsed;
    if (!consume(bytes, "data: {\"id\":") || !integer(bytes, parsed.id) || parsed.id == 0 ||
        !consume(bytes, ",\"seq\":") || !integer(bytes, parsed.sequence) ||
        parsed.sequence == 0 || parsed.sequence > stream_tokens ||
        !consume(bytes, ",\"token\":") || !integer(bytes, parsed.token) || bytes != "}\n\n") {
        return Status::bad_sse;
    }
    out = parsed;
    return Status::ok;
}

} // namespace chaos::wire
