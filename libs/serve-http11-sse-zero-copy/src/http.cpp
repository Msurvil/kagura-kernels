#include "serve/http.hpp"
#include "syntax.hpp"
#include "target.hpp"

#include <algorithm>
#include <charconv>

namespace serve {
namespace {

errc start_line(std::string_view s, request_view& r) noexcept {
    const auto first = s.find(' ');
    if (!first || first == s.npos) return errc::invalid_start_line;
    r.method = s.substr(0, first);
    for (char c : r.method)
        if (!detail::token_char(c)) return errc::invalid_start_line;
    s.remove_prefix(first + 1);
    const auto second = s.find(' ');
    if (second == s.npos) return errc::invalid_start_line;
    r.version = s.substr(second + 1);
    if (r.version != "HTTP/1.1") return errc::invalid_start_line;
    r.target = s.substr(0, second);
    return detail::parse_target(r) ? errc::none : errc::invalid_target;
}

errc connection(std::string_view s, bool& keep_alive) noexcept {
    for (;;) {
        const auto comma = s.find(',');
        const auto token = detail::trim(s.substr(0, comma));
        if (token.empty()) return errc::invalid_connection;
        for (char c : token)
            if (!detail::token_char(c)) return errc::invalid_connection;
        if (detail::iequal(token, "close")) keep_alive = false;
        if (detail::iequal(token, "content-length") || detail::iequal(token, "transfer-encoding")
            || detail::iequal(token, "host")) return errc::ambiguous_framing;
        if (comma == s.npos) return errc::none;
        s.remove_prefix(comma + 1);
    }
}

} // namespace

std::optional<std::string_view> request_view::header(std::string_view name) const noexcept {
    for (const auto& h : headers)
        if (detail::iequal(h.name, name)) return h.value;
    return std::nullopt;
}

body_range::iterator::iterator(std::string_view wire, bool chunked) noexcept {
    if (chunked) {
        rest_ = wire;
        ++*this;
    } else {
        current_ = wire;
    }
}

body_range::iterator& body_range::iterator::operator++() noexcept {
    current_ = {};
    if (rest_.empty()) return *this;
    // Lengths and delimiters have already been checked by wire_reader.
    const auto end = rest_.find("\r\n");
    std::size_t n = 0;
    if (end == rest_.npos) return *this;
    std::from_chars(rest_.data(), rest_.data() + end, n, 16);
    rest_.remove_prefix(end + 2);
    if (!n || rest_.size() < 2 || n > rest_.size() - 2) return *this;
    current_ = rest_.substr(0, n);
    rest_.remove_prefix(n + 2);
    return *this;
}

request_parser::request_parser(limits bounds) noexcept : bounds_(bounds), reader_(bounds) {
    bounds_.max_headers = (std::min)(bounds.max_headers, header_capacity);
    reader_ = detail::wire_reader(bounds_);
}

void request_parser::reset() noexcept {
    reader_ = detail::wire_reader(bounds_);
    request_ = {};
    last_ = {status::need_more, 0};
    base_ = nullptr;
    body_start_ = 0;
    host_ = false;
}

result request_parser::fail(errc error) noexcept {
    last_.state = status::error;
    last_.error = error;
    return last_;
}

errc request_parser::add_header(field item) noexcept {
    const auto [name, value] = item;
    if (detail::iequal(name, "host")) {
        if (host_ || !detail::authority(value, false)) return errc::invalid_host;
        host_ = true;
    } else if (detail::iequal(name, "content-length")) {
        if (request_.content_length || request_.chunked) return errc::ambiguous_framing;
        std::size_t n;
        if (!detail::decimal(value, n)) return errc::invalid_content_length;
        if (n > bounds_.max_body_bytes) return errc::body_too_large;
        request_.content_length = n;
    } else if (detail::iequal(name, "transfer-encoding")) {
        if (request_.chunked || request_.content_length) return errc::ambiguous_framing;
        if (!detail::iequal(value, "chunked")) return errc::invalid_transfer_encoding;
        request_.chunked = true;
    } else if (detail::iequal(name, "connection")) {
        if (const auto e = connection(value, request_.keep_alive); e != errc::none) return e;
    }
    const auto n = request_.headers.size();
    fields_[n] = item;
    request_.headers = {fields_.data(), n + 1};
    return errc::none;
}

result request_parser::parse(std::string_view buffer) noexcept {
    if (last_.state != status::need_more) return last_;
    if (base_ && (buffer.data() != base_ || buffer.size() < last_.consumed))
        return fail(errc::buffer_changed);
    if (!buffer.empty()) base_ = buffer.data();

    auto input = buffer.substr(last_.consumed);
    for (;;) {
        if (body_start_ && !request_.chunked) {
            const auto n = request_.content_length.value_or(0);
            request_.body_size = (std::min)(n, buffer.size() - body_start_);
            last_.consumed = body_start_ + request_.body_size;
            if (n == request_.body_size) {
                request_.wire_body = buffer.substr(body_start_, n);
                last_.state = status::complete;
            }
            return last_;
        }

        const auto p = reader_.next(input);
        last_.consumed = buffer.size() - input.size();
        using enum detail::kind;
        switch (p.type) {
        case need_more: return last_;
        case error: return fail(p.error);
        case start:
            if (const auto e = start_line(p.bytes, request_); e != errc::none) return fail(e);
            break;
        case header:
            if (const auto e = add_header(p.item); e != errc::none) return fail(e);
            break;
        case head_end:
            if (!host_) return fail(errc::invalid_host);
            body_start_ = last_.consumed;
            break;
        case payload:
            request_.body_size += p.bytes.size();
            reader_.consume_payload(input, p.bytes.size());
            break;
        case trailer: {
            auto* first = fields_.data() + request_.headers.size();
            const auto n = request_.trailers.size();
            first[n] = p.item;
            request_.trailers = {first, n + 1};
            break;
        }
        case complete:
            request_.wire_body = buffer.substr(body_start_, last_.consumed - body_start_);
            last_.state = status::complete;
            return last_;
        }
    }
}

result request_parser::finish() noexcept {
    if (last_.state == status::need_more) return fail(errc::unexpected_eof);
    return last_;
}

} // namespace serve
