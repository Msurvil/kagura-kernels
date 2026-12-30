#pragma once

#include <cstddef>
#include <span>
#include <string_view>

namespace serve {

enum class status { need_more, complete, error, event, comment };

enum class errc {
    none, buffer_changed, unexpected_eof, invalid_start_line, invalid_target,
    invalid_line_ending, line_too_long, headers_too_large, too_many_headers,
    invalid_field, invalid_host, invalid_content_length, invalid_transfer_encoding,
    ambiguous_framing, invalid_connection, body_too_large, metadata_too_large,
    invalid_chunk, forbidden_trailer, invalid_content_type, event_too_large,
    incomplete_event
};

struct result {
    status state;
    std::size_t consumed;
    errc error = errc::none;
};

struct limits {
    std::size_t max_headers = 64;
    std::size_t max_header_bytes = 16 * 1024;
    std::size_t max_line_bytes = 8 * 1024;
    std::size_t max_body_bytes = 16 * 1024 * 1024;
    std::size_t max_chunk_metadata_bytes = 64 * 1024;
};

struct field {
    std::string_view name;
    std::string_view value;
};

namespace detail {

enum class kind { need_more, error, start, header, head_end, payload, trailer, complete };

struct part {
    kind type;
    std::string_view bytes = {};
    field item = {};
    errc error = errc::none;
};

// In-place for requests. In streaming mode, only HTTP control lines need storage.
class wire_reader {
public:
    explicit wire_reader(limits bounds) noexcept : left_(bounds) {}
    wire_reader(limits bounds, std::span<char> scratch) noexcept
        : left_(bounds), scratch_(scratch), streaming_(true) {}

    part next(std::string_view& input) noexcept;
    void consume_payload(std::string_view& input, std::size_t n) noexcept;

private:
    enum class phase { start, headers, size, data, cr, lf, trailers, done };
    errc read_line(std::string_view& input, std::string_view& line) noexcept;

    limits left_;
    std::span<char> scratch_{};
    bool streaming_ = false;
    phase phase_ = phase::start;
    std::size_t length_ = 0;
    bool cr_ = false;
    std::size_t remaining_ = 0;
};

} // namespace detail
} // namespace serve
