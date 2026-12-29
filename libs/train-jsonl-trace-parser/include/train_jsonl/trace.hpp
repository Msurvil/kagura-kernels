#pragma once

#include "train_jsonl/json.hpp"

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace train_jsonl {

// Absolute byte positions in the original stream. The end is exclusive.
// JSON values include their delimiters. An empty range denotes a missing field.
struct ByteRange {
    std::uint64_t begin = 0, end = 0;
    explicit operator bool() const noexcept { return end > begin; }
    std::string_view view(std::string_view source) const;
    bool operator==(const ByteRange&) const = default;
};

struct Warning {
    std::uint64_t line, offset; // one-based line, zero-based absolute byte
    JsonError error;
    bool operator==(const Warning&) const = default;
};

struct Record {
    std::uint64_t line;
    ByteRange source;
    bool operator==(const Record&) const = default;
};

enum class EventKind { user, assistant, system, reasoning, tool_call, tool_result };

struct Event {
    EventKind kind;
    std::uint64_t line;
    ByteRange source;
    ByteRange content;
    ByteRange call_id;
    ByteRange name;
    std::uint64_t chars;
    std::size_t first_text{}, text_count{};
    bool operator==(const Event&) const = default;
};

struct TokenUsage {
    std::uint64_t input_tokens{}, output_tokens{}, total_tokens{};
    bool operator==(const TokenUsage&) const = default;
};

struct UsageEvent {
    std::uint64_t line;
    ByteRange source;
    TokenUsage tokens;
    bool cumulative;
    bool operator==(const UsageEvent&) const = default;
};

struct Summary {
    std::size_t records, turns, reasoning_events, tool_calls, tool_results, parse_warnings;
    std::uint64_t total_chars;
    TokenUsage usage;
    bool operator==(const Summary&) const = default;
};

struct SessionTrace {
    std::string session_id;
    std::vector<Record> records;
    std::vector<Event> events;
    // Indexes into events, stable across vector reallocations.
    std::vector<std::size_t> turns, reasoning_events, tool_calls, tool_results;
    std::vector<ByteRange> text_parts;
    std::vector<UsageEvent> usage_events;
    TokenUsage usage;
    std::uint64_t total_chars{};
    std::vector<Warning> parse_warnings;

    Summary summary() const noexcept;
    std::span<const ByteRange> turn_text(std::size_t turn) const;
    void write_jsonl(std::ostream& output, std::string_view original) const;
    void clear() noexcept;
};

class TraceParser {
public:
    // Optional streaming output. The caller owns the stream.
    explicit TraceParser(std::ostream* canonical_output = nullptr) : output_(canonical_output) {}

    void reset() noexcept;
    void feed(std::string_view chunk);
    const SessionTrace& finish();
    const SessionTrace& trace() const noexcept { return trace_; }

    // Both convenience methods reset the parser before starting.
    const SessionTrace& parse(std::string_view input);
    const SessionTrace& read(std::istream& input);

private:
    void line(std::string_view text);
    SessionTrace trace_;
    JsonParser json_;
    std::string pending_;
    std::ostream* output_;
    std::uint64_t line_number_{}, line_offset_{};
    bool finished_{}, have_session_id_{};
};

} // namespace train_jsonl
