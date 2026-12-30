#include "serve/framing.hpp"
#include "syntax.hpp"

#include <charconv>
#include <system_error>

namespace serve::detail {
namespace {

part failure(errc error) noexcept { return {kind::error, {}, {}, error}; }

bool parse_field(std::string_view s, field& item) noexcept {
    std::size_t i = 0;
    while (i < s.size() && token_char(s[i])) ++i;
    if (i == 0 || i == s.size() || s[i] != ':') return false;
    item = {s.substr(0, i), trim(s.substr(i + 1))};
    for (char c : item.value)
        if (!value_char(c)) return false;
    return true;
}

bool forbidden(std::string_view name) noexcept {
    constexpr std::string_view names[] = {
        "content-length", "transfer-encoding", "host", "connection", "trailer",
        "te", "upgrade", "keep-alive", "content-encoding", "content-type",
        "content-range", "authorization", "proxy-authorization", "expect"
    };
    for (auto n : names)
        if (iequal(n, name)) return true;
    return false;
}

void skip_ows(std::string_view& s) noexcept {
    while (!s.empty() && whitespace(s.front())) s.remove_prefix(1);
}

bool read_token(std::string_view& s) noexcept {
    const auto before = s.size();
    while (!s.empty() && token_char(s.front())) s.remove_prefix(1);
    return s.size() != before;
}

bool extension_value(std::string_view& s) noexcept {
    if (s.empty() || s.front() != '"') return read_token(s);
    s.remove_prefix(1);
    while (!s.empty()) {
        char c = s.front();
        s.remove_prefix(1);
        if (c == '"') return true;
        if (c == '\\') {
            if (s.empty()) return false;
            c = s.front();
            s.remove_prefix(1);
        }
        if (!value_char(c)) return false;
    }
    return false;
}

bool chunk_size(std::string_view s, std::size_t& n) noexcept {
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, n, 16);
    if (parsed.ec != std::errc{}) return false;
    s.remove_prefix(static_cast<std::size_t>(parsed.ptr - s.data()));
    while (!s.empty()) {
        skip_ows(s);
        if (s.empty() || s.front() != ';') return false;
        s.remove_prefix(1);
        skip_ows(s);
        if (!read_token(s)) return false;
        auto suffix = s;
        skip_ows(suffix);
        if (!suffix.empty() && suffix.front() == '=') {
            suffix.remove_prefix(1);
            skip_ows(suffix);
            if (!extension_value(suffix)) return false;
            s = suffix;
        }
    }
    return true;
}

} // namespace

errc wire_reader::read_line(std::string_view& input, std::string_view& line) noexcept {
    const bool size_line = phase_ == phase::size;
    while (!input.empty()) {
        if (length_ == left_.max_line_bytes || (streaming_ && length_ == scratch_.size()))
            return errc::line_too_long;
        if (!size_line) {
            if (!left_.max_header_bytes) return errc::headers_too_large;
            --left_.max_header_bytes;
        } else if (!streaming_) {
            if (!left_.max_chunk_metadata_bytes) return errc::metadata_too_large;
            --left_.max_chunk_metadata_bytes;
        }
        const char c = input.front();
        input.remove_prefix(1);
        ++length_;
        if (cr_) {
            if (c != '\n') return errc::invalid_line_ending;
            // A request prefix always begins at the same address, even across calls.
            const char* start = streaming_ ? scratch_.data() : input.data() - length_;
            line = {start, length_ - 2};
            length_ = 0;
            cr_ = false;
            break;
        }
        if (c == '\n') return errc::invalid_line_ending;
        cr_ = c == '\r';
        if (streaming_) scratch_[length_ - 1] = c;
    }
    return errc::none;
}

part wire_reader::next(std::string_view& input) noexcept {
    for (;;) {
        if (phase_ == phase::done) return {kind::complete};
        if (input.empty()) return {kind::need_more};
        if (phase_ == phase::data) return {kind::payload, input.substr(0, remaining_)};
        if (phase_ == phase::cr || phase_ == phase::lf) {
            if (!streaming_) {
                if (!left_.max_chunk_metadata_bytes) return failure(errc::metadata_too_large);
                --left_.max_chunk_metadata_bytes;
            }
            const bool cr = phase_ == phase::cr;
            if (input.front() != (cr ? '\r' : '\n')) return failure(errc::invalid_chunk);
            input.remove_prefix(1);
            phase_ = cr ? phase::lf : phase::size;
            continue;
        }

        std::string_view line;
        const auto error = read_line(input, line);
        if (error != errc::none) return failure(error);
        if (line.data() == nullptr) return {kind::need_more};

        if (phase_ == phase::start) {
            phase_ = phase::headers;
            return {kind::start, line};
        }
        if (phase_ == phase::size) {
            if (!chunk_size(line, remaining_)) return failure(errc::invalid_chunk);
            if (!streaming_) {
                if (remaining_ > left_.max_body_bytes) return failure(errc::body_too_large);
                left_.max_body_bytes -= remaining_;
            }
            phase_ = remaining_ ? phase::data : phase::trailers;
            continue;
        }
        if (line.empty()) {
            if (phase_ == phase::headers) {
                phase_ = phase::size;
                return {kind::head_end};
            }
            phase_ = phase::done;
            return {kind::complete};
        }
        if (!left_.max_headers) return failure(errc::too_many_headers);
        --left_.max_headers;
        field item;
        if (!parse_field(line, item)) return failure(errc::invalid_field);
        if (phase_ == phase::trailers && forbidden(item.name)) return failure(errc::forbidden_trailer);
        return {phase_ == phase::headers ? kind::header : kind::trailer, {}, item};
    }
}

void wire_reader::consume_payload(std::string_view& input, std::size_t n) noexcept {
    input.remove_prefix(n);
    remaining_ -= n;
    if (!remaining_) phase_ = phase::cr;
}

} // namespace serve::detail
