// SPDX-License-Identifier: MIT
#pragma once

#include "syntax.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string_view>

namespace http_router {

struct Limits {
    std::size_t request_line_bytes = 8192;
    std::size_t header_bytes = 16384;
    std::size_t body_bytes = 16 * 1024 * 1024;
    std::size_t chunk_metadata_bytes = 65536;
};

enum class Framing { none, content_length, chunked };
enum class ParseState { need_more, complete, error };

struct ParseResult {
    ParseState state = ParseState::need_more;
    int status = 0; // HTTP error code, or zero
    std::size_t consumed = 0; // safe to discard only upon completion
};

struct Header {
    std::string_view name;
    std::string_view value;
};

template<std::size_t MaxHeaders>
struct Request {
    std::string_view method, target, path, query, version, authority;
    std::array<Header, MaxHeaders> fields{};
    std::size_t header_count = 0;
    std::size_t trailer_count = 0;
    std::size_t header_bytes = 0;
    Framing framing = Framing::none;
    std::size_t content_length = 0;
    std::size_t body_size = 0; // payload octets, excluding chunk metadata
    std::string_view body; // wire representation, including any chunk framing and trailers
    bool keep_alive = false;

    [[nodiscard]] std::span<const Header> headers() const noexcept {
        return std::span{fields}.first(header_count);
    }

    [[nodiscard]] std::span<const Header> trailers() const noexcept {
        return std::span{fields}.subspan(header_count, trailer_count);
    }

    [[nodiscard]] std::string_view header(std::string_view name) const noexcept {
        for (const auto& field : headers()) {
            if (detail::equal_ci(field.name, name)) return field.value;
        }
        return {};
    }
};

// Pass the complete, growing prefix at a stable address until reset().
// No part of the buffer is retained by the parser after reset().
template<std::size_t MaxHeaders = 64>
class HttpRequestParser {
    using View = std::string_view;
    enum class Phase { request_line, fields, fixed, chunk_size, chunk_data, trailers };

public:
    constexpr explicit HttpRequestParser(Limits limits = {}) noexcept
        : limits_(limits), budget_(limits.request_line_bytes) {}

    [[nodiscard]] const Request<MaxHeaders>& request() const noexcept { return req_; }
    [[nodiscard]] bool headers_complete() const noexcept { return req_.header_bytes != 0; }

    void reset() noexcept { *this = HttpRequestParser(limits_); }

    [[nodiscard]] ParseResult parse(View input) noexcept {
        if (result_.state != ParseState::need_more) return result_;
        if (input.size() < previous_size_ || (previous_size_ && input.data() != base_))
            return fail(400);
        base_ = input.data();
        previous_size_ = input.size();

        while (true) {
            if (phase_ == Phase::fixed || phase_ == Phase::chunk_data) {
                const auto available = input.size() - pos_;
                if (available < pending_) return result_;
                if (phase_ == Phase::fixed) {
                    pos_ += pending_;
                    return finish(input);
                }
                const auto end = pos_ + pending_;
                if (available == pending_) return result_;
                if (input[end] != '\r') return fail(400);
                if (available - pending_ == 1) return result_;
                if (input[end + 1] != '\n') return fail(400);
                if (budget_ < 2) return fail(413);
                budget_ -= 2;
                pos_ = scan_ = end + 2;
                phase_ = Phase::chunk_size;
            }

            View line;
            if (!next_line(input, line)) return result_;
            int error = 0;
            if (phase_ == Phase::request_line) {
                error = request_line(line);
                phase_ = Phase::fields;
                budget_ = limits_.header_bytes;
            } else if (phase_ == Phase::chunk_size) {
                error = chunk_size(line);
            } else if (!line.empty()) {
                error = field(line);
            } else if (phase_ == Phase::trailers) {
                return finish(input);
            } else {
                error = end_headers();
                if (!error && req_.framing != Framing::chunked && !pending_)
                    return finish(input);
            }
            if (error) return fail(error);
        }
    }

private:
    Limits limits_;
    std::size_t budget_;
    Request<MaxHeaders> req_{};
    ParseResult result_{};
    Phase phase_ = Phase::request_line;
    const char* base_ = nullptr;
    std::size_t previous_size_ = 0;
    std::size_t pos_ = 0, scan_ = 0, pending_ = 0;
    bool has_host_ = false, has_authorization_ = false;
    bool close_ = false, keep_ = false, unsupported_coding_ = false;

    ParseResult fail(int code) noexcept {
        return result_ = {ParseState::error, code, 0};
    }

    ParseResult finish(View input) noexcept {
        req_.body = input.substr(req_.header_bytes, pos_ - req_.header_bytes);
        return result_ = {ParseState::complete, 0, pos_};
    }

    // pos_ starts the line. Only a CR at a read boundary needs a second look.
    bool next_line(View input, View& line) noexcept {
        const auto end = scan_ + (std::min)(budget_, input.size() - scan_);
        auto i = scan_;
        for (; i < end; ++i) {
            const auto c = static_cast<unsigned char>(input[i]);
            if ((c >= 32 && c != 127) || c == '\t') continue;
            if (c == '\r' && i + 1 == end) break;
            if (c != '\r' || input[i + 1] != '\n') {
                fail(400);
                return false;
            }
            line = input.substr(pos_, i - pos_);
            budget_ -= i + 2 - scan_;
            pos_ = scan_ = i + 2;
            return true;
        }
        // Reject as soon as the entire byte allowance has been inspected.
        if (end - scan_ == budget_)
            fail(phase_ == Phase::request_line ? 414 : phase_ == Phase::fields ? 431 : 413);
        budget_ -= i - scan_;
        scan_ = i;
        return false;
    }

    int request_line(View line) noexcept {
        req_.method = detail::take(line, ' ');
        req_.target = detail::take(line, ' ');
        if (!detail::token(req_.method) || req_.target.empty() ||
            (line != "HTTP/1.1" && line != "HTTP/1.0")) return 400;
        if (detail::method_index(req_.method) == detail::methods.size()) return 501;
        req_.version = line.substr(5);

        View target = req_.target;
        if (req_.method == "CONNECT") {
            if (!detail::authority(target, true)) return 400;
            req_.authority = target;
            return 0;
        }
        if (target == "*") {
            req_.path = target;
            return req_.method == "OPTIONS" ? 0 : 400;
        }
        if (!target.starts_with('/')) {
            if (detail::equal_ci(target.substr(0, 7), "http://")) target.remove_prefix(7);
            else if (detail::equal_ci(target.substr(0, 8), "https://")) target.remove_prefix(8);
            else return 400;
            req_.authority = target.substr(0, target.find_first_of("/?"));
            if (!detail::authority(req_.authority)) return 400;
            target.remove_prefix(req_.authority.size());
        }
        req_.path = detail::take(target, '?');
        req_.query = target;
        return detail::uri_chars(req_.path, "/:@") && detail::uri_chars(req_.query, "/:@?") ? 0 : 400;
    }

    int content_length(View value) noexcept {
        if (req_.framing == Framing::chunked) return 400;
        while (true) {
            const auto item = detail::trim(detail::take(value, ','));
            if (item.empty()) return 400;
            std::size_t length = 0;
            for (char c : item) {
                if (!detail::digit(c)) return 400;
                const auto d = static_cast<std::size_t>(c - '0');
                if (d > limits_.body_bytes || length > (limits_.body_bytes - d) / 10) return 413;
                length = length * 10 + d;
            }
            if (req_.framing == Framing::content_length && req_.content_length != length) return 400;
            req_.framing = Framing::content_length;
            req_.content_length = length;
            if (value.empty()) return 0;
        }
    }

    int transfer_encoding(View value) noexcept {
        if (req_.version != "1.1" || req_.framing != Framing::none) return 400;
        while (!value.empty()) {
            const auto item = detail::trim(detail::take(value, ','));
            if (!detail::token(item)) return 400;
            if (detail::equal_ci(item, "chunked")) {
                if (!value.empty()) return 400;
                req_.framing = Framing::chunked;
                return 0;
            }
            unsupported_coding_ = true;
        }
        return 400; // The final request coding must be chunked.
    }

    int field(View line) noexcept {
        if (req_.header_count + req_.trailer_count == MaxHeaders) return 431;
        const auto colon = line.find(':');
        if (colon == View::npos) return 400;
        const auto name = line.substr(0, colon);
        auto value = detail::trim(line.substr(colon + 1));
        if (!detail::token(name)) return 400;
        const auto is = [name](View key) { return detail::equal_ci(name, key); };

        if (phase_ == Phase::trailers) {
            if (is("Content-Length") || is("Transfer-Encoding") || is("Host") ||
                is("Connection") || is("Authorization") || is("Proxy-Authorization") ||
                is("Trailer") || is("TE") ||
                is("Content-Encoding") || is("Content-Type") || is("Content-Range")) return 400;
            req_.fields[req_.header_count + req_.trailer_count++] = {name, value};
            return 0;
        }

        req_.fields[req_.header_count++] = {name, value};
        if (is("Host")) {
            if (has_host_ || !detail::authority(value)) return 400;
            has_host_ = true;
            if (req_.authority.empty()) req_.authority = value;
        } else if (is("Authorization")) {
            if (has_authorization_) return 400;
            has_authorization_ = true;
        } else if (is("Content-Length")) {
            if (value.ends_with(',')) return 400;
            return content_length(value);
        } else if (is("Transfer-Encoding")) {
            if (value.ends_with(',')) return 400;
            return transfer_encoding(value);
        } else if (is("Connection")) {
            if (value.empty() || value.ends_with(',')) return 400;
            while (!value.empty()) {
                const auto item = detail::trim(detail::take(value, ','));
                if (!detail::token(item) || detail::equal_ci(item, "Host") ||
                    detail::equal_ci(item, "Content-Length") ||
                    detail::equal_ci(item, "Transfer-Encoding")) return 400;
                close_ |= detail::equal_ci(item, "close");
                keep_ |= detail::equal_ci(item, "keep-alive");
            }
        }
        return 0;
    }

    int end_headers() noexcept {
        if (req_.version == "1.1" && !has_host_) return 400;
        if (unsupported_coding_) return 501;
        if (req_.content_length > View::npos - pos_) return 413;
        req_.header_bytes = pos_;
        req_.keep_alive = !close_ && (req_.version == "1.1" || keep_);
        if (req_.framing == Framing::chunked) {
            phase_ = Phase::chunk_size;
            budget_ = limits_.chunk_metadata_bytes;
        } else {
            phase_ = Phase::fixed;
            pending_ = req_.body_size = req_.content_length;
        }
        return 0;
    }

    int chunk_size(View line) noexcept {
        if (line.empty() || detail::hex(line.front()) < 0) return 400;
        const auto remaining = limits_.body_bytes - req_.body_size;
        pending_ = 0;
        while (!line.empty()) {
            const int digit = detail::hex(line.front());
            if (digit < 0) break;
            const auto d = static_cast<std::size_t>(digit);
            if (d > remaining || pending_ > (remaining - d) / 16) return 413;
            pending_ = pending_ * 16 + d;
            line.remove_prefix(1);
        }
        if (!detail::chunk_extensions(line)) return 400;
        if (pending_ > View::npos - pos_ || View::npos - pos_ - pending_ < 2) return 413;
        req_.body_size += pending_;
        phase_ = pending_ ? Phase::chunk_data : Phase::trailers;
        return 0;
    }
};

} // namespace http_router
