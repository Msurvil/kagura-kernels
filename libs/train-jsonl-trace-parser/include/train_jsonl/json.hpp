#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace train_jsonl {

enum class Kind { missing, object, array, string, number, boolean, null };
enum class JsonError {
    none, unexpected_end, expected_value, expected_key, expected_colon,
    expected_separator, trailing_data, invalid_literal, invalid_number,
    invalid_escape, invalid_utf8, invalid_surrogate, control_character
};

struct ParseError {
    JsonError code{};
    std::size_t offset{};
};

namespace detail {
// Preorder layout. A container's width skips all its descendants in one step.
struct Node {
    std::size_t begin, end, key_begin, key_end, width, chars;
    Kind kind;
};
} // namespace detail

// A borrowed handle. Both the original text and the parser's current arena
// must remain valid. Iteration visits values, with keys available on members.
class JsonValue {
public:
    JsonValue() = default;
    explicit operator bool() const noexcept { return node_ != nullptr; }
    Kind kind() const noexcept { return node_ ? node_->kind : Kind::missing; }
    std::size_t offset() const noexcept { return node_ ? node_->begin : 0; }
    std::size_t end_offset() const noexcept { return node_ ? node_->end : 0; }
    std::size_t string_chars() const noexcept { return node_ ? node_->chars : 0; }
    std::string_view raw() const noexcept;
    std::string_view raw_key() const noexcept;
    bool equals(std::string_view text) const noexcept;
    bool key_equals(std::string_view text) const noexcept;
    JsonValue get(std::string_view key) const noexcept;
    bool decode(std::string& output) const;
    bool as_uint64(std::uint64_t& output) const noexcept;

    class Iterator {
    public:
        JsonValue operator*() const noexcept { return JsonValue(text_, current_); }
        Iterator& operator++() noexcept { current_ += current_->width; return *this; }
        bool operator==(const Iterator& other) const noexcept { return current_ == other.current_; }
    private:
        friend class JsonValue;
        Iterator(std::string_view text, const detail::Node* current) : text_(text), current_(current) {}
        std::string_view text_;
        const detail::Node* current_;
    };
    Iterator begin() const noexcept { return {text_, node_ ? node_ + 1 : nullptr}; }
    Iterator end() const noexcept { return {text_, node_ ? node_ + node_->width : nullptr}; }

private:
    friend class JsonParser;
    JsonValue(std::string_view text, const detail::Node* node) : text_(text), node_(node) {}
    std::string_view text_;
    const detail::Node* node_ = nullptr;
};

class JsonParser {
public:
    void reserve(std::size_t values, std::size_t depth);
    [[nodiscard]] JsonValue parse(std::string_view text);
    ParseError error() const noexcept { return error_; }

private:
    std::vector<detail::Node> nodes_;
    std::vector<std::size_t> parents_;
    ParseError error_{};
};

} // namespace train_jsonl
