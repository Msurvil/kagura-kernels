// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace json_arena {

enum class Backend { Auto, Scalar, AVX2 };

// Resolves Auto and unavailable AVX2 requests to a safe implementation.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

struct ParseOptions {
    std::size_t max_depth = 128;
    Backend backend = Backend::Auto;
};

enum class ErrorCode {
    None, InputTooLarge, UnexpectedEnd, UnexpectedToken, InvalidLiteral,
    InvalidNumber, LeadingZero, NumberOutOfRange, UnescapedControl,
    InvalidEscape, InvalidUnicodeEscape, InvalidSurrogate, InvalidUtf8,
    UnterminatedString, ExpectedKey, ExpectedColon, ExpectedCommaOrEnd,
    TrailingComma, TrailingGarbage, DepthExceeded
};

struct ParseError {
    ErrorCode code = ErrorCode::None;
    std::size_t offset = 0;
    explicit operator bool() const noexcept { return code != ErrorCode::None; }
    bool operator==(const ParseError&) const = default;
};

enum class Type : std::uint32_t { Invalid, Null, Bool, Int64, Double, String, Array, Object };

// Preorder, with a string node for each object key. next skips the entire subtree.
struct TapeNode {
    Type type;
    std::uint32_t next;
    std::uint64_t payload;
    bool operator==(const TapeNode&) const = default;
};
static_assert(sizeof(TapeNode) == 16);

class JsonTape;

// A non-owning handle. Replacing, moving or destroying the tape invalidates it.
class JsonValue {
public:
    JsonValue() = default;
    explicit operator bool() const noexcept { return tape_ != nullptr; }
    [[nodiscard]] Type type() const noexcept;

    // Typed accessors require an exact type match.
    [[nodiscard]] bool as_bool() const noexcept;
    [[nodiscard]] std::int64_t as_int64() const noexcept;
    [[nodiscard]] double as_double() const noexcept;
    [[nodiscard]] std::string_view as_string() const noexcept;

    [[nodiscard]] std::size_t size() const noexcept; // elements or members, otherwise 0
    [[nodiscard]] JsonValue at(std::size_t index) const noexcept;
    [[nodiscard]] JsonValue find(std::string_view key) const noexcept;

    class iterator;
    [[nodiscard]] iterator begin() const noexcept;
    [[nodiscard]] iterator end() const noexcept;

    // Zero indent is compact. A span receives a prefix and no NUL terminator.
    [[nodiscard]] std::string dump(unsigned indent = 0) const;
    void dump(std::string& out, unsigned indent = 0) const;
    [[nodiscard]] std::size_t dump(std::span<char> out, unsigned indent = 0) const;

private:
    friend class JsonTape;
    JsonValue(const JsonTape* tape, std::uint32_t index) : tape_(tape), index_(index) {}
    const TapeNode& node() const noexcept;
    const JsonTape* tape_ = nullptr;
    std::uint32_t index_ = 0;
};

// Both arrays and objects iterate over values. key() provides the member name.
class JsonValue::iterator {
public:
    using iterator_category = std::input_iterator_tag;
    using value_type = JsonValue;
    using difference_type = std::ptrdiff_t;
    using reference = JsonValue;
    using pointer = void;

    iterator() = default;
    [[nodiscard]] JsonValue operator*() const noexcept;
    [[nodiscard]] std::string_view key() const noexcept;
    iterator& operator++() noexcept;
    iterator operator++(int) noexcept;
    bool operator==(const iterator&) const = default;

private:
    friend class JsonValue;
    iterator(const JsonTape* tape, std::uint32_t pos, bool object)
        : tape_(tape), pos_(pos), object_(object) {}
    const JsonTape* tape_ = nullptr;
    std::uint32_t pos_ = 0;
    bool object_ = false;
};

class JsonTape {
public:
    // Reuses storage. A failed parse leaves an empty tape.
    [[nodiscard]] ParseError parse(std::string_view input, ParseOptions options = {});
    [[nodiscard]] JsonValue root() const noexcept {
        return nodes_.empty() ? JsonValue{} : JsonValue(this, 0);
    }
    [[nodiscard]] std::span<const TapeNode> nodes() const noexcept { return nodes_; }
    [[nodiscard]] std::string_view strings() const noexcept { return strings_; }
    [[nodiscard]] std::string dump(unsigned indent = 0) const { return root().dump(indent); }
    void dump(std::string& out, unsigned indent = 0) const { root().dump(out, indent); }
    [[nodiscard]] std::size_t dump(std::span<char> out, unsigned indent = 0) const {
        return root().dump(out, indent);
    }
    bool operator==(const JsonTape&) const = default;

private:
    std::vector<TapeNode> nodes_;
    std::string strings_;
};

struct ParseResult {
    JsonTape tape;
    ParseError error;
    explicit operator bool() const noexcept { return !error; }
};

[[nodiscard]] ParseResult parse(std::string_view input, ParseOptions options = {});

} // namespace json_arena
