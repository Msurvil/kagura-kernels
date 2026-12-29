// SPDX-License-Identifier: MIT
#include "sse_framer/sse_framer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace sse {
namespace {

std::string_view save(char* dest, std::string_view src) noexcept {
    if (!src.empty() && src.data() != dest) {
        std::memmove(dest, src.data(), src.size());
    }
    return {dest, src.size()};
}

constexpr int hex_digit(char c) noexcept {
    if ('0' <= c && c <= '9') return c - '0';
    if ('a' <= c && c <= 'f') return c - 'a' + 10;
    if ('A' <= c && c <= 'F') return c - 'A' + 10;
    return -1;
}

constexpr bool token(char c) noexcept {
    return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9')
        || std::string_view("!#$%&'*+-.^_\x60|~").find(c) != std::string_view::npos;
}

constexpr bool field_char(char c) noexcept {
    return c == '\t' || (static_cast<unsigned char>(c) >= 0x20 && c != '\x7f');
}

} // namespace

SseStreamParser::SseStreamParser(std::span<char> scratch, Framing framing,
                                 std::size_t max_line_bytes) noexcept
    : scratch_(scratch), framing_(framing), max_line_(max_line_bytes) {}

void SseStreamParser::reset() noexcept {
    error_ = ParseError::none;
    state_ = State::size;
    remaining_ = http_line_ = 0;
    trailer_value_ = false;
    frame_bytes_ = line_bytes_ = data_bytes_ = event_bytes_ = 0;
    has_data_ = false;
    first_line_ = true;
}

ParseError SseStreamParser::finish() noexcept {
    if (error_ == ParseError::none) {
        if (framing_ == Framing::http_chunked && !http_complete()) {
            error_ = ParseError::truncated_http;
        } else if (frame_bytes_ != 0) {
            error_ = ParseError::truncated_frame;
        }
    }
    return error_;
}

ParseResult SseStreamParser::consume(std::string_view input, Sink sink) {
    std::size_t used = 0;
    while (used < input.size() && error_ == ParseError::none && !http_complete()) {
        if (framing_ == Framing::sse) {
            used += consume_sse(input.substr(used), sink);
        } else if (state_ == State::body) {
            const auto n = consume_sse(input.substr(used, remaining_), sink);
            used += n;
            remaining_ -= n;
            if (remaining_ == 0) state_ = State::body_cr;
        } else {
            consume_http_char(input[used++]);
        }
    }
    return {error_, used};
}

std::size_t SseStreamParser::consume_sse(std::string_view input, Sink sink) {
    // Between slices, scratch holds [joined data][partial line]...[event type].
    // Within a slice complete lines can instead borrow views into input.
    char* const begin = scratch_.data();
    char* const end = begin + scratch_.size();
    std::string_view data(begin, data_bytes_);
    std::string_view event(end - event_bytes_, event_bytes_);
    auto persist = [&] {
        data = save(begin, data);
        event = save(end - event.size(), event);
        data_bytes_ = data.size();
        event_bytes_ = event.size();
    };

    std::size_t used = 0;
    while (used < input.size()) {
        const auto available = scratch_.size() - frame_bytes_;
        if (available == 0) {
            error_ = ParseError::frame_too_large;
            return used;
        }

        // Bound scans even when an entire oversized input arrives at once.
        auto window = input.substr(used, available);
        const auto line_room = max_line_ - (std::min)(max_line_, line_bytes_);
        if (window.size() > line_room && window.size() - line_room > 2) {
            window = window.substr(0, line_room + 2);
        }
        const auto lf = window.find('\n');
        const auto piece = window.substr(0, lf);
        const bool complete = lf != std::string_view::npos;
        const auto taken = piece.size() + (complete ? 1U : 0U);
        used += taken;
        frame_bytes_ += taken;

        if (!complete) {
            const auto len = line_bytes_ + piece.size();
            if (len - (piece.back() == '\r' ? 1U : 0U) > max_line_) {
                error_ = ParseError::line_too_long;
                return used;
            }
            persist();
            std::memcpy(begin + data_bytes_ + line_bytes_, piece.data(), piece.size());
            line_bytes_ = len;
            if (used == input.size()) return used;
            continue;
        }

        const bool split = line_bytes_ != 0;
        auto line = piece;
        if (split) {
            char* const partial = begin + data_bytes_;
            if (!piece.empty()) std::memcpy(partial + line_bytes_, piece.data(), piece.size());
            line = {partial, line_bytes_ + piece.size()};
            line_bytes_ = 0;
        }
        if (line.ends_with('\r')) line.remove_suffix(1);
        if (line.size() > max_line_) {
            error_ = ParseError::line_too_long;
            return used;
        }
        if (line.find('\r') != std::string_view::npos) {
            error_ = ParseError::invalid_line_ending;
            return used;
        }
        if (first_line_) {
            first_line_ = false;
            if (line.starts_with("\xef\xbb\xbf")) line.remove_prefix(3);
        }
        if (line.empty()) {
            frame_bytes_ = data_bytes_ = event_bytes_ = 0;
            const bool dispatch = has_data_;
            has_data_ = false;
            if (dispatch) {
                sink.call(sink.context, {event.empty() ? "message" : event, data, data == "[DONE]"});
            }
            data = event = {};
            continue;
        }

        const auto colon = line.find(':');
        const auto field = line.substr(0, colon);
        auto value = colon == std::string_view::npos ? std::string_view{} : line.substr(colon + 1);
        if (value.starts_with(' ')) value.remove_prefix(1);
        if (field == "event") {
            // Free the partial-line region before more data can be joined.
            event = split ? save(end - value.size(), value) : value;
        } else if (field == "data") {
            if (has_data_) {
                data = save(begin, data);
                begin[data.size()] = '\n';
                save(begin + data.size() + 1, value);
                data = {begin, data.size() + 1 + value.size()};
            } else {
                data = value;
                has_data_ = true;
            }
        }
    }
    persist();
    return used;
}

// Parse chunk metadata incrementally, without borrowing any SSE scratch.
// http_line_ counts the characters before the current byte, excluding CRLF.
void SseStreamParser::consume_http_char(char c) noexcept {
    const bool ws = c == ' ' || c == '\t';
    const bool metadata = state_ != State::body_cr && state_ != State::body_lf &&
                          state_ != State::size_lf && state_ != State::trailer_lf;
    if (metadata && c != '\r' && http_line_ == max_line_) {
        error_ = ParseError::line_too_long;
        return;
    }

    auto end_or_extension = [&](ParseError invalid) {
        if (c == '\r') state_ = State::size_lf;
        else if (c == ';') state_ = State::extension_name_start;
        else if (ws) state_ = State::after_size;
        else error_ = invalid;
    };
    constexpr auto bad_ext = ParseError::invalid_chunk_extension;
    switch (state_) {
        case State::size: {
            const int digit = hex_digit(c);
            if (digit >= 0) {
                const auto value = static_cast<std::size_t>(digit);
                if (remaining_ > ((std::numeric_limits<std::size_t>::max)() - value) / 16) {
                    error_ = ParseError::chunk_size_overflow;
                    return;
                }
                remaining_ = remaining_ * 16 + value;
            } else if (http_line_ == 0) {
                error_ = ParseError::invalid_chunk_size;
            } else {
                end_or_extension(ParseError::invalid_chunk_size);
            }
            break;
        }
        case State::after_size:
            if (c == ';') state_ = State::extension_name_start;
            else if (!ws) error_ = bad_ext;
            break;
        case State::extension_name_start:
            if (token(c)) state_ = State::extension_name;
            else if (!ws) error_ = bad_ext;
            break;
        case State::extension_name:
            if (c == '=') state_ = State::value_start;
            else if (ws) state_ = State::after_name;
            else if (!token(c)) end_or_extension(bad_ext);
            break;
        case State::after_name:
            if (c == '=') state_ = State::value_start;
            else if (c == ';') state_ = State::extension_name_start;
            else if (!ws) error_ = bad_ext;
            break;
        case State::value_start:
            if (c == '"') state_ = State::quoted_value;
            else if (token(c)) state_ = State::token_value;
            else if (!ws) error_ = bad_ext;
            break;
        case State::token_value:
            if (!token(c)) end_or_extension(bad_ext);
            break;
        case State::quoted_value:
            if (c == '"') state_ = State::after_quote;
            else if (c == '\\') state_ = State::escaped;
            else if (!field_char(c)) error_ = bad_ext;
            break;
        case State::escaped:
            if (field_char(c)) state_ = State::quoted_value;
            else error_ = bad_ext;
            break;
        case State::after_quote:
            end_or_extension(bad_ext);
            break;
        case State::size_lf:
            if (c != '\n') error_ = ParseError::invalid_chunk_ending;
            else state_ = remaining_ == 0 ? State::trailer : State::body;
            http_line_ = 0;
            return;
        case State::body_cr:
            if (c != '\r') error_ = ParseError::invalid_chunk_ending;
            else state_ = State::body_lf;
            return;
        case State::body_lf:
            if (c != '\n') error_ = ParseError::invalid_chunk_ending;
            else state_ = State::size;
            return;
        case State::trailer:
            if (c == '\r') {
                if (http_line_ != 0 && !trailer_value_) error_ = ParseError::invalid_trailer;
                else state_ = State::trailer_lf;
            } else if (trailer_value_) {
                if (!field_char(c)) error_ = ParseError::invalid_trailer;
            } else if (c == ':' && http_line_ != 0) {
                trailer_value_ = true;
            } else if (!token(c)) {
                error_ = ParseError::invalid_trailer;
            }
            break;
        case State::trailer_lf:
            if (c != '\n') {
                error_ = ParseError::invalid_chunk_ending;
            } else if (http_line_ == 0) {
                state_ = State::complete;
                if (frame_bytes_ != 0) error_ = ParseError::truncated_frame;
            } else {
                state_ = State::trailer;
                trailer_value_ = false;
                http_line_ = 0;
            }
            return;
        case State::body:
        case State::complete:
            return; // Handled by consume().
    }
    if (c != '\r') ++http_line_;
}

} // namespace sse
