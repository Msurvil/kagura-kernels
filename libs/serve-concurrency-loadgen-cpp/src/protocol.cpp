#include "protocol.hpp"
#include "json.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace loadgen {
namespace {

constexpr std::size_t max_event = 1024 * 1024;
constexpr std::size_t max_body = 64 * 1024 * 1024;

[[noreturn]] void fail(const char* message) { throw std::runtime_error(message); }

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (auto& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool control(unsigned char c) { return (c < 32 && c != '\t') || c == 127; }

} // namespace

std::size_t parse_size(std::string_view value, int base) {
    std::size_t n = 0;
    const auto end = value.data() + value.size();
    const auto r = std::from_chars(value.data(), end, n, base);
    if (r.ec != std::errc{} || r.ptr != end) fail("invalid HTTP length");
    return n;
}

std::pair<std::string, std::string_view> header_field(std::string_view line) {
    const auto sep = line.find(':');
    if (sep == 0 || sep == line.npos) fail("malformed HTTP field");
    const auto name = lower(line.substr(0, sep));
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789!#$%&'*+-.^_\x60|~") != name.npos)
        fail("invalid HTTP field name");
    const auto value = trim(line.substr(sep + 1));
    if (std::any_of(value.begin(), value.end(), control)) fail("invalid HTTP field value");
    return {name, value};
}

void Events::feed(std::string_view bytes, Nanoseconds offset) {
    for (const char c : bytes) {
        const bool skip = cr_ && c == '\n';
        cr_ = c == '\r';
        if (skip) continue;
        if (cr_ || c == '\n') {
            line(offset);
            line_.clear();
        } else {
            if (line_.size() >= max_event) fail("SSE line too large");
            line_ += c;
        }
    }
}

void Events::line(Nanoseconds offset) {
    std::string_view s(line_);
    if (first_ && s.starts_with("\xef\xbb\xbf")) s.remove_prefix(3);
    first_ = false;
    if (s.empty()) {
        if (!data_.empty()) {
            data_.pop_back();
            dispatch(offset);
            data_.clear();
        }
        return;
    }
    const auto sep = s.find(':');
    if (s.substr(0, sep) != "data") return; // Comments, id, event, retry, unknown fields.
    if (done_) fail("SSE data after [DONE]");
    s = sep == s.npos ? std::string_view{} : s.substr(sep + 1);
    if (s.starts_with(' ')) s.remove_prefix(1);
    if (data_.size() + s.size() + 1 > max_event) fail("SSE event too large");
    data_.append(s);
    data_ += '\n';
}

void Events::dispatch(Nanoseconds offset) {
    if (trim(data_) == "[DONE]") {
        done_ = true;
        return;
    }
    try {
        const auto root = json::parse(data_);
        if (const auto* error = root.find("error"); error && !error->is_null())
            fail("server returned an SSE error");
        const auto& choices = root.at("choices").as<json::Value::Array>();
        if (choices.empty()) return; // Optional final usage event.
        const auto& delta = choices.front().at("delta");
        const auto* content = delta.find("content");
        if (!content || content->is_null()) return;
        const auto& text = content->as<std::string>();
        if (!text.empty()) tokens_.push_back({text, offset});
    } catch (const std::bad_variant_access&) {
        fail("invalid OpenAI SSE event type");
    }
}

void Events::finish() const {
    if (!done_ || !line_.empty() || !data_.empty()) fail("incomplete SSE stream or missing [DONE]");
    if (tokens_.empty()) fail("no content tokens");
}

void Response::feed(std::string_view bytes, Nanoseconds offset) {
    while (!bytes.empty()) {
        if (complete()) fail("bytes after HTTP body");
        if (state_ == State::fixed || state_ == State::chunk || state_ == State::until_eof) {
            const auto n = state_ == State::until_eof ? bytes.size() : std::min(remaining_, bytes.size());
            if (n > max_body - body_bytes_) fail("HTTP body too large");
            body_bytes_ += n;
            events_.feed(bytes.substr(0, n), offset);
            bytes.remove_prefix(n);
            if (state_ != State::until_eof) {
                remaining_ -= n;
                if (remaining_ == 0) {
                    if (state_ == State::fixed) finish();
                    else state_ = State::chunk_end;
                }
            }
            continue;
        }

        const auto c = bytes.front();
        bytes.remove_prefix(1);
        if ((state_ == State::status || state_ == State::headers || state_ == State::trailers) &&
            ++metadata_bytes_ > 65536) fail("HTTP headers too large");
        if (c == '\n') {
            if (line_.empty() || line_.back() != '\r') fail("expected CRLF");
            line_.pop_back();
            line();
            line_.clear();
        } else {
            if (line_.size() >= 8192 || line_.ends_with('\r')) fail("invalid HTTP line");
            line_ += c;
        }
    }
}

void Response::line() {
    const std::string_view s(line_);
    switch (state_) {
    case State::status: {
        if (!(s.starts_with("HTTP/1.1 ") || s.starts_with("HTTP/1.0 ")) || s.size() < 12 ||
            (s.size() > 12 && s[12] != ' ') || std::any_of(s.begin(), s.end(), control))
            fail("malformed HTTP status");
        const auto code = s.substr(9, 3);
        if (code.find_first_not_of("0123456789") != code.npos) fail("invalid HTTP status code");
        if (code != "200") throw std::runtime_error("HTTP status " + std::string(code));
        state_ = State::headers;
        break;
    }
    case State::headers: {
        if (s.empty()) {
            if (chunked_) state_ = State::chunk_size;
            else if (!has_length_) state_ = State::until_eof;
            else if (remaining_ == 0) finish();
            else state_ = State::fixed;
            break;
        }
        auto [name, value] = header_field(s);
        if (name == "content-length") {
            if (has_length_ || chunked_) fail("ambiguous HTTP framing");
            has_length_ = true;
            remaining_ = parse_size(value);
            if (remaining_ > max_body) fail("HTTP body too large");
        } else if (name == "transfer-encoding") {
            if (has_length_ || chunked_ || lower(value) != "chunked")
                fail("unsupported or ambiguous transfer encoding");
            chunked_ = true;
        } else if (name == "content-type" &&
                   lower(trim(value.substr(0, value.find(';')))) != "text/event-stream") {
            fail("expected text/event-stream");
        } else if (name == "content-encoding" && lower(value) != "identity") {
            fail("unsupported HTTP content encoding");
        }
        break;
    }
    case State::chunk_size:
        if (std::any_of(s.begin(), s.end(), control)) fail("invalid chunk extension");
        remaining_ = parse_size(s.substr(0, s.find(';')), 16);
        if (remaining_ > max_body - body_bytes_) fail("HTTP chunk too large");
        state_ = remaining_ ? State::chunk : State::trailers;
        break;
    case State::chunk_end:
        if (!s.empty()) fail("missing CRLF after chunk");
        state_ = State::chunk_size;
        break;
    case State::trailers:
        if (s.empty()) finish();
        else {
            const auto name = header_field(s).first;
            if (name == "content-length" || name == "transfer-encoding") fail("invalid HTTP trailer");
        }
        break;
    default: fail("invalid HTTP parser state");
    }
}

void Response::finish() {
    events_.finish();
    state_ = State::complete;
}

void Response::eof() {
    if (state_ == State::until_eof) finish();
    if (!complete()) fail("truncated HTTP response");
}

} // namespace loadgen
