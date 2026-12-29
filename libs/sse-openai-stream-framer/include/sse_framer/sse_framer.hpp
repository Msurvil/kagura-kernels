// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace sse {

enum class Framing { sse, http_chunked };

struct ChunkInfo {
    std::string_view id;
    std::uint64_t created;
    std::string_view model;
};

struct ToolCall {
    std::uint32_t index;
    std::string_view arguments;
    std::string_view id{};    // Optional on continuation deltas.
    std::string_view name{};
};

struct Usage {
    std::uint64_t prompt_tokens;
    std::uint64_t completion_tokens;
};

enum class WriteError { none, buffer_too_small, overflow };

struct [[nodiscard]] WriteResult {
    WriteError error;
    std::size_t written;   // Zero on error. Discard any partial buffer contents.
    std::size_t required;  // Exact capacity, or zero on arithmetic overflow.
    constexpr explicit operator bool() const noexcept { return error == WriteError::none; }
};

// Inputs must be valid UTF-8 and must not alias the output buffer.
class SseChunkWriter {
public:
    explicit constexpr SseChunkWriter(Framing framing = Framing::sse) noexcept
        : framing_(framing) {}

    WriteResult content(std::span<char>, const ChunkInfo&, std::string_view text) const noexcept;
    WriteResult reasoning(std::span<char>, const ChunkInfo&, std::string_view text) const noexcept;
    WriteResult tool_call(std::span<char>, const ChunkInfo&, const ToolCall&) const noexcept;
    WriteResult finish(std::span<char>, const ChunkInfo&, std::string_view reason) const noexcept;
    WriteResult usage(std::span<char>, const ChunkInfo&, Usage) const noexcept;
    WriteResult done(std::span<char>) const noexcept;

    // Send separately after the last framed SSE event in HTTP chunked mode.
    static constexpr std::string_view http_end = "0\r\n\r\n";

private:
    Framing framing_;
};

struct SseEvent {
    std::string_view event; // "message" if no event type was supplied.
    std::string_view data;
    bool is_done;
};

enum class ParseError {
    none,
    line_too_long,
    frame_too_large,
    invalid_line_ending,
    invalid_chunk_size,
    chunk_size_overflow,
    invalid_chunk_extension,
    invalid_chunk_ending,
    invalid_trailer,
    truncated_http,
    truncated_frame
};

struct [[nodiscard]] ParseResult {
    ParseError error;
    std::size_t consumed; // Stops at the end of a chunked body, even with pipelined input.
    constexpr explicit operator bool() const noexcept { return error == ParseError::none; }
};

class SseStreamParser {
public:
    // Scratch must remain exclusively available. Its capacity caps an entire
    // decoded SSE frame, including ignored lines and the final blank line.
    explicit SseStreamParser(std::span<char> scratch, Framing framing = Framing::sse,
                             std::size_t max_line_bytes = 8192) noexcept;
    SseStreamParser(const SseStreamParser&) = delete;
    SseStreamParser& operator=(const SseStreamParser&) = delete;

    // Event views are valid only during the callback. Do not reenter the parser.
    template<class Callback>
    ParseResult feed(std::string_view bytes, Callback&& on_event) {
        auto invoke = [&on_event](SseEvent event) { on_event(event); };
        return consume(bytes, {&invoke, [](void* fn, SseEvent event) {
            (*static_cast<decltype(invoke)*>(fn))(event);
        }});
    }

    [[nodiscard]] ParseError finish() noexcept; // Check for truncation at EOF.
    [[nodiscard]] bool http_complete() const noexcept { return state_ == State::complete; }
    void reset() noexcept;

private:
    struct Sink {
        void* context;
        void (*call)(void*, SseEvent);
    };
    enum class State {
        size, after_size, extension_name_start, extension_name, after_name,
        value_start, token_value, quoted_value, escaped, after_quote,
        size_lf, body, body_cr, body_lf, trailer, trailer_lf, complete
    };

    ParseResult consume(std::string_view, Sink);
    std::size_t consume_sse(std::string_view, Sink);
    void consume_http_char(char) noexcept;

    std::span<char> scratch_;
    Framing framing_;
    std::size_t max_line_;
    ParseError error_ = ParseError::none;
    State state_ = State::size;
    std::size_t remaining_ = 0;
    std::size_t http_line_ = 0;
    bool trailer_value_ = false;

    std::size_t frame_bytes_ = 0;
    std::size_t line_bytes_ = 0;
    std::size_t data_bytes_ = 0;
    std::size_t event_bytes_ = 0;
    bool has_data_ = false;
    bool first_line_ = true;
};

} // namespace sse
