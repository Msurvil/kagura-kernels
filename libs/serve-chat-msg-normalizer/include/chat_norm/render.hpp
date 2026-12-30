#pragma once

#include "chat_norm/message.hpp"

#include <string>
#include <vector>

namespace chat_norm {

enum class Format { ChatML, RoleTags };

inline constexpr std::size_t count_bytes(std::string_view text) noexcept {
    return text.size();
}

// The counter receives complete rendered message fragments, excluding image markers.
using TokenCounter = std::size_t (*)(std::string_view);

struct ChatTemplate {
    Format format{Format::ChatML};
    TokenCounter count{count_bytes};
};

struct RenderedMessage {
    Message message;
    std::size_t offset;
    std::size_t bytes;
    std::size_t tokens;
    bool starts_exchange;
};

class Prompt {
public:
    Status status() const noexcept { return status_; }
    std::span<const RenderedMessage> messages() const noexcept { return messages_; }
    std::string_view text() const noexcept { return text_; }
    std::size_t total_tokens() const noexcept { return tokens_; }
    std::size_t omitted_exchanges() const noexcept { return omitted_; }
    bool summarized() const noexcept { return summarized_; }

private:
    friend class Renderer;
    friend class BudgetTruncator;
    explicit Prompt(Status status) : status_(status) {}
    Prompt(ChatTemplate style, std::string_view text, std::span<const RenderedMessage> messages,
           std::size_t tokens, std::size_t omitted = 0, bool summarized = false)
        : style_(style), text_(text), messages_(messages), tokens_(tokens), omitted_(omitted),
          summarized_(summarized) {}

    Status status_{};
    ChatTemplate style_{};
    std::string_view text_{};
    std::span<const RenderedMessage> messages_{};
    std::size_t tokens_{};
    std::size_t omitted_{};
    bool summarized_{};
};

class Renderer {
public:
    // The prompt borrows this renderer's buffers and the history's message content.
    [[nodiscard]] Prompt render(History history, ChatTemplate style = {}) &;

private:
    std::string text_;
    std::vector<RenderedMessage> messages_;
};

} // namespace chat_norm
