#pragma once

#include "serve/framing.hpp"

namespace serve::sse {

// Writers return bytes written, or zero without modifying the destination.
[[nodiscard]] std::size_t write_headers(std::span<char> out) noexcept;
[[nodiscard]] std::size_t write_event(std::span<char> out, std::string_view data) noexcept;
[[nodiscard]] std::size_t write_comment(std::span<char> out,
                                        std::string_view text = "keep-alive") noexcept;
[[nodiscard]] std::size_t write_end(std::span<char> out) noexcept;

class decoder {
public:
    decoder(std::span<char> http_line, std::span<char> event_storage, limits bounds = {}) noexcept;
    decoder(const decoder&) = delete;
    decoder& operator=(const decoder&) = delete;

    // Supply fresh bytes. consumed is relative to this call. Reoffer any suffix.
    [[nodiscard]] result feed(std::string_view input) noexcept;
    [[nodiscard]] result finish() noexcept;
    // Valid for event and comment results until the next call.
    [[nodiscard]] std::string_view value() const noexcept { return value_; }

private:
    enum class mode { name, data, comment, ignore };
    errc header(field item) noexcept;
    status character(char c) noexcept;
    status end_line() noexcept;
    bool start_data() noexcept;
    bool append(char c) noexcept;
    std::string_view slice(std::size_t offset) const noexcept;
    result fail(errc error, std::size_t consumed) noexcept;

    detail::wire_reader reader_;
    std::span<char> storage_;
    bool type_seen_ = false;
    bool chunked_ = false;
    status state_ = status::need_more;
    errc error_ = errc::none;
    std::string_view value_;
    mode mode_ = mode::name;
    std::size_t used_ = 0;
    std::size_t comment_start_ = 0;
    unsigned matched_ = 0;
    unsigned bom_ = 0;
    bool skip_lf_ = false;
    bool skip_space_ = false;
    bool have_data_ = false;
};

} // namespace serve::sse
