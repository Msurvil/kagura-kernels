#include "serve/sse.hpp"
#include "syntax.hpp"

#include <charconv>
#include <cstring>

namespace serve::sse {
namespace {

constexpr std::string_view response =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: keep-alive\r\n"
    "Transfer-Encoding: chunked\r\n\r\n";

std::size_t literal(std::span<char> out, std::string_view s) noexcept {
    if (out.size() < s.size()) return 0;
    std::memcpy(out.data(), s.data(), s.size());
    return s.size();
}

std::size_t frame(std::span<char> out, std::string_view text, bool comment) noexcept {
    const std::string_view prefix = comment ? ": " : "data: ";
    if (text.size() > out.size()) return 0;
    std::size_t spare = out.size() - text.size();
    if (spare < prefix.size() + 2) return 0;
    spare -= prefix.size() + 2;
    for (char c : text) {
        if (c == '\r') return 0;
        if (c == '\n') {
            if (comment || spare < prefix.size()) return 0;
            spare -= prefix.size();
        }
    }
    // Reserve the entire frame before touching caller memory.
    char hex[2 * sizeof(std::size_t)];
    const auto end = std::to_chars(hex, hex + sizeof(hex), out.size() - spare, 16).ptr;
    const auto digits = static_cast<std::size_t>(end - hex);
    if (spare < digits + 4) return 0;
    char* dest = out.data();
    const auto put = [&dest](std::string_view s) {
        if (!s.empty()) {
            std::memcpy(dest, s.data(), s.size());
            dest += s.size();
        }
    };
    put({hex, digits});
    put("\r\n");
    put(prefix);
    for (;;) {
        const auto lf = text.find('\n');
        put(text.substr(0, lf));
        if (lf == text.npos) break;
        put("\n");
        put(prefix);
        text.remove_prefix(lf + 1);
    }
    put("\n\n\r\n");
    return static_cast<std::size_t>(dest - out.data());
}

bool event_type(std::string_view s) noexcept {
    const auto semi = s.find(';');
    if (!detail::iequal(detail::trim(s.substr(0, semi)), "text/event-stream")) return false;
    if (semi == s.npos) return true;
    s = detail::trim(s.substr(semi + 1));
    const auto equal = s.find('=');
    if (equal == s.npos || !detail::iequal(detail::trim(s.substr(0, equal)), "charset")) return false;
    const auto charset = detail::trim(s.substr(equal + 1));
    return detail::iequal(charset, "utf-8") || detail::iequal(charset, "\"utf-8\"");
}

} // namespace

std::size_t write_headers(std::span<char> out) noexcept { return literal(out, response); }
std::size_t write_event(std::span<char> out, std::string_view data) noexcept {
    return frame(out, data, false);
}
std::size_t write_comment(std::span<char> out, std::string_view text) noexcept {
    return frame(out, text, true);
}
std::size_t write_end(std::span<char> out) noexcept { return literal(out, "0\r\n\r\n"); }

decoder::decoder(std::span<char> http_line, std::span<char> event_storage, limits bounds) noexcept
    : reader_(bounds, http_line), storage_(event_storage) {}

errc decoder::header(field item) noexcept {
    if (detail::iequal(item.name, "content-type")) {
        if (type_seen_ || !event_type(item.value)) return errc::invalid_content_type;
        type_seen_ = true;
    } else if (detail::iequal(item.name, "transfer-encoding")) {
        if (chunked_ || !detail::iequal(item.value, "chunked")) return errc::invalid_transfer_encoding;
        chunked_ = true;
    } else if (detail::iequal(item.name, "content-length")) {
        return errc::ambiguous_framing;
    }
    return errc::none;
}

bool decoder::append(char c) noexcept {
    if (used_ == storage_.size()) return false;
    storage_[used_++] = c;
    return true;
}

bool decoder::start_data() noexcept {
    if (have_data_ && !append('\n')) return false;
    have_data_ = true;
    mode_ = mode::data;
    return true;
}

std::string_view decoder::slice(std::size_t offset) const noexcept {
    if (used_ == offset) return {};
    return {storage_.data() + offset, used_ - offset};
}

status decoder::end_line() noexcept {
    status outcome = status::need_more;
    if (mode_ == mode::comment) {
        value_ = slice(comment_start_);
        used_ = comment_start_;
        outcome = status::comment;
    } else if (mode_ == mode::name) {
        if (matched_ == 4 && !start_data()) return status::error;
        if (!matched_ && have_data_) {
            value_ = slice(0);
            used_ = 0;
            have_data_ = false;
            outcome = status::event;
        }
    }
    mode_ = mode::name;
    matched_ = 0;
    skip_space_ = false;
    return outcome;
}

status decoder::character(char c) noexcept {
    // HTTP chunk boundaries do not delimit SSE lines or UTF-8 sequences.
    constexpr std::string_view signature = "\xef\xbb\xbf";
    if (bom_ < signature.size()) {
        if (c == signature[bom_]) {
            ++bom_;
            return status::need_more;
        }
        if (bom_) mode_ = mode::ignore;
        bom_ = 3;
    }
    if (skip_lf_) {
        skip_lf_ = false;
        if (c == '\n') return status::need_more;
    }
    if (c == '\n' || c == '\r') {
        skip_lf_ = c == '\r';
        return end_line();
    }
    if (mode_ == mode::name) {
        constexpr std::string_view name = "data";
        if (c == ':') {
            if (!matched_) {
                comment_start_ = used_;
                mode_ = mode::comment;
            } else if (matched_ == name.size()) {
                if (!start_data()) return status::error;
            } else {
                mode_ = mode::ignore;
            }
            skip_space_ = true;
        } else if (matched_ < name.size() && c == name[matched_]) {
            ++matched_;
        } else {
            mode_ = mode::ignore;
        }
    } else if (mode_ != mode::ignore) {
        const bool skip = skip_space_ && c == ' ';
        skip_space_ = false;
        if (!skip && !append(c)) return status::error;
    }
    return status::need_more;
}

result decoder::fail(errc error, std::size_t consumed) noexcept {
    state_ = status::error;
    error_ = error;
    return {state_, consumed, error};
}

result decoder::feed(std::string_view input) noexcept {
    if (state_ != status::need_more) return {state_, 0, error_};
    const auto total = input.size();
    value_ = {};
    for (;;) {
        const auto p = reader_.next(input);
        const auto consumed = total - input.size();
        using enum detail::kind;
        switch (p.type) {
        case need_more: return {status::need_more, consumed};
        case error: return fail(p.error, consumed);
        case start:
            if (!p.bytes.starts_with("HTTP/1.1 200 ")) return fail(errc::invalid_start_line, consumed);
            for (char c : p.bytes)
                if (!detail::value_char(c)) return fail(errc::invalid_start_line, consumed);
            break;
        case header:
            if (const auto e = this->header(p.item); e != errc::none) return fail(e, consumed);
            break;
        case head_end:
            if (!type_seen_) return fail(errc::invalid_content_type, consumed);
            if (!chunked_) return fail(errc::invalid_transfer_encoding, consumed);
            break;
        case payload: {
            std::size_t n = 0;
            for (char c : p.bytes) {
                ++n;
                const auto outcome = character(c);
                if (outcome == status::need_more) continue;
                reader_.consume_payload(input, n);
                if (outcome == status::error) return fail(errc::event_too_large, consumed + n);
                return {outcome, consumed + n};
            }
            reader_.consume_payload(input, n);
            break;
        }
        case trailer: break;
        case complete:
            if (have_data_ || matched_ || mode_ != mode::name || (bom_ && bom_ < 3))
                return fail(errc::incomplete_event, consumed);
            state_ = status::complete;
            return {state_, consumed};
        }
    }
}

result decoder::finish() noexcept {
    if (state_ == status::need_more) return fail(errc::unexpected_eof, 0);
    return {state_, 0, error_};
}

} // namespace serve::sse
