#pragma once

#include <cstddef>
#include <span>
#include <string_view>

namespace chat_norm {

enum class Role { System, User, Assistant, ToolCall, ToolResult, ImagePlaceholder };

// All views borrow their bytes. For an image, content is the opaque asset key.
struct Message {
    Role role;
    std::string_view content;
    std::string_view call_id{};
    std::size_t image_tokens{};

    static constexpr Message image(std::string_view key, std::size_t tokens) noexcept {
        return {Role::ImagePlaceholder, key, {}, tokens};
    }
    static constexpr Message call(std::string_view id, std::string_view payload) noexcept {
        return {Role::ToolCall, payload, id};
    }
    static constexpr Message result(std::string_view id, std::string_view payload) noexcept {
        return {Role::ToolResult, payload, id};
    }
};

enum class Error {
    None,
    InvalidMessage,
    DuplicateCall,
    DuplicateResult,
    OrphanCall,
    OrphanResult,
    ExpectedUser,
    RepeatedRole,
    TokenOverflow,
    SystemTooLarge,
    InvalidOptions
};

inline constexpr std::size_t no_index = static_cast<std::size_t>(-1);

struct Status {
    Error error{Error::None};
    std::size_t index{no_index};
    constexpr explicit operator bool() const noexcept { return error == Error::None; }
};

// Only a normalizer can produce a nonempty canonical history.
class History {
public:
    Status status() const noexcept { return status_; }
    std::span<const Message> messages() const noexcept { return messages_; }
    std::size_t dropped_orphans() const noexcept { return dropped_; }

private:
    friend class Normalizer;
    explicit History(Status status) : status_(status) {}
    History(std::span<const Message> messages, std::size_t dropped)
        : messages_(messages), dropped_(dropped) {}

    Status status_{};
    std::span<const Message> messages_{};
    std::size_t dropped_{};
};

} // namespace chat_norm
