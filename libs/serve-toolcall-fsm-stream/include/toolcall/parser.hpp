#pragma once

#include "events.hpp"

#include <array>
#include <concepts>
#include <memory>
#include <type_traits>

namespace toolcall {

class Parser final {
public:
    static constexpr std::size_t max_name_bytes = 256;
    static constexpr std::size_t max_json_depth = 128; // Includes the call object.

    // The listener must outlive this parser. Callbacks must not reenter it.
    template<class Listener>
        requires std::is_object_v<Listener> && std::invocable<Listener&, const Event&>
    explicit Parser(Listener& listener) noexcept
        : context_(const_cast<void*>(static_cast<const void*>(std::addressof(listener)))),
          emit_([](void* context, const Event& event) {
              (*static_cast<Listener*>(context))(event);
          }) {}

    Parser(const Parser&) = delete;
    Parser& operator=(const Parser&) = delete;

    void feed(std::string_view chunk);
    void finish();
    void reset() noexcept;

    [[nodiscard]] std::size_t bytes_consumed() const noexcept { return offset_; }
    [[nodiscard]] std::size_t pending_prefix_bytes() const noexcept { return pending_; }

private:
    enum class Mode : unsigned char {
        text, think, reasoning, analysis, body, first_item, next_item, separator,
        json, payload_end, wrapper_end, function_name, call_name, parameter_name,
        parameter_attribute, attribute_end, parameters, parameter_value, recovery
    };
    enum class Wrapper { xml, fence, both };
    enum class Mark : unsigned;
    enum class Phase : unsigned char {
        first_key, key, colon, member, object_end, first_element, element, array_end
    };
    enum class Field { other, name, arguments };
    enum class Token {
        none, string, literal, minus, zero, integer, dot, fraction, exponent, sign, power
    };
    enum class Escape { plain, slash, hex, low_slash, low_u };
    enum class StringRole { skip, key, name };

    void* context_;
    void (*emit_)(void*, const Event&);
    void send(const Event& event) const { emit_(context_, event); }

    std::size_t offset_ = 0;
    CallId id_ = 0;
    Mode mode_ = Mode::text;
    Wrapper wrapper_ = Wrapper::xml;
    bool finished_ = false;
    bool active_ = false;
    bool list_ = false;
    bool function_ = false;
    bool has_arguments_ = false;
    bool recovery_quotes_ = false;
    bool recovery_string_ = false;
    bool recovery_escape_ = false;

    std::array<char, 32> prefix_{};
    std::size_t pending_ = 0;
    unsigned candidates_ = 0;

    // One reusable, bounded slot for decoded names and parameter keys.
    std::array<char, max_name_bytes> name_{};
    std::size_t length_ = 0;
    std::array<Phase, max_json_depth> stack_{};
    std::size_t depth_ = 0;
    Field field_ = Field::other;
    Token token_ = Token::none;
    Escape escape_ = Escape::plain;
    StringRole role_ = StringRole::skip;
    std::string_view literal_{};
    unsigned hex_ = 0;
    unsigned digits_ = 0;
    unsigned high_ = 0;
    bool copying_ = false;
    const char* fragment_ = nullptr;
    std::size_t fragment_size_ = 0;

    [[nodiscard]] bool reasoning() const noexcept;
    [[nodiscard]] unsigned marks() const noexcept;
    bool match(char byte);
    void mark(Mark tag);
    void ordinary(std::string_view bytes);
    void structural(char byte);
    void tagged_name(char byte);
    void tagged_start();
    void quoted_text(std::string_view value);
    void open(Wrapper wrapper);
    void start_call();
    void argument(std::string_view bytes);
    void flush_fragment();
    void end_call(bool complete);
    void fail(WarningCode code = WarningCode::invalid_syntax);

    void begin_json();
    void json_byte(const char* p);
    void json_value(char byte);
    void close_container();
    void string_byte(unsigned char byte);
    void decoded(unsigned codepoint);
    void store(char byte);
    void finish_string();
    bool number_byte(char byte);
};

} // namespace toolcall
