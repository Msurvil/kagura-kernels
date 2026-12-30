#pragma once

#include "serve/framing.hpp"

#include <array>
#include <iterator>
#include <optional>

namespace serve {

// Iterates a validated wire body without joining or modifying its chunks.
class body_range {
public:
    class iterator {
    public:
        using value_type = std::string_view;
        using difference_type = std::ptrdiff_t;
        using iterator_concept = std::input_iterator_tag;

        value_type operator*() const noexcept { return current_; }
        iterator& operator++() noexcept;
        void operator++(int) noexcept { ++*this; }
        bool operator==(std::default_sentinel_t) const noexcept { return current_.empty(); }

    private:
        friend class body_range;
        iterator(std::string_view wire, bool chunked) noexcept;
        std::string_view current_;
        std::string_view rest_;
    };

    iterator begin() const noexcept { return iterator(wire_, chunked_); }
    std::default_sentinel_t end() const noexcept { return {}; }

private:
    friend struct request_view;
    body_range(std::string_view wire, bool chunked) noexcept : wire_(wire), chunked_(chunked) {}
    std::string_view wire_;
    bool chunked_;
};

struct request_view {
    std::string_view method, target, path, query, authority, version;
    std::span<const field> headers, trailers;
    std::optional<std::size_t> content_length;
    bool chunked = false;
    bool keep_alive = true;
    std::size_t body_size = 0;
    std::string_view wire_body;

    [[nodiscard]] std::optional<std::string_view> header(std::string_view name) const noexcept;
    [[nodiscard]] body_range body() const noexcept { return body_range(wire_body, chunked); }
};

class request_parser {
public:
    static constexpr std::size_t header_capacity = 64;
    explicit request_parser(limits bounds = {}) noexcept;

    request_parser(const request_parser&) = delete;
    request_parser& operator=(const request_parser&) = delete;

    // Reoffer the same buffer with a growing prefix. consumed is cumulative.
    [[nodiscard]] result parse(std::string_view buffer) noexcept;
    [[nodiscard]] result finish() noexcept;
    [[nodiscard]] const request_view& request() const noexcept { return request_; }
    void reset() noexcept;

private:
    errc add_header(field item) noexcept;
    result fail(errc error) noexcept;

    limits bounds_;
    detail::wire_reader reader_;
    std::array<field, header_capacity> fields_;
    request_view request_{};
    result last_{status::need_more, 0};
    const char* base_ = nullptr;
    std::size_t body_start_ = 0;
    bool host_ = false;
};

} // namespace serve
