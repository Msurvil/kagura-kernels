#include "render_detail.hpp"

#include <limits>

namespace chat_norm {
namespace {

bool add_tokens(std::size_t& total, std::size_t amount) {
    if (amount > std::numeric_limits<std::size_t>::max() - total) {
        return false;
    }
    total += amount;
    return true;
}

std::string_view speaker(Role role) {
    switch (role) {
    case Role::System:
        return "system";
    case Role::User:
    case Role::ImagePlaceholder:
        return "user";
    case Role::Assistant:
    case Role::ToolCall:
        return "assistant";
    case Role::ToolResult:
        return "tool";
    }
    return {};
}

void escape(std::string& output, std::string_view value, bool attribute = false) {
    std::size_t start = 0;
    for (std::size_t i = 0; i < value.size(); ++i) {
        std::string_view replacement;
        switch (value[i]) {
        case '&': replacement = "&amp;"; break;
        case '<': replacement = "&lt;"; break;
        case '>': replacement = "&gt;"; break;
        case '"':
            if (!attribute) {
                continue;
            }
            replacement = "&quot;";
            break;
        default:
            continue;
        }
        output.append(value.substr(start, i - start));
        output.append(replacement);
        start = i + 1;
    }
    output.append(value.substr(start));
}

void write_body(std::string& output, const Message& message) {
    if (message.role == Role::ImagePlaceholder) {
        output.append("<image id=\"");
        escape(output, message.content, true);
        output.append("\"/>");
    } else if (message.role == Role::ToolCall || message.role == Role::ToolResult) {
        const bool call = message.role == Role::ToolCall;
        output.append(call ? "<tool_call id=\"" : "<tool_result id=\"");
        escape(output, message.call_id, true);
        output.append("\">");
        escape(output, message.content);
        output.append(call ? "</tool_call>" : "</tool_result>");
    } else {
        escape(output, message.content);
    }
}

} // namespace

std::optional<RenderedMessage> detail::append_message(std::string& output,
    std::span<const Message> messages, std::size_t index, ChatTemplate style) {
    const auto& message = messages[index];
    const auto name = speaker(message.role);
    const bool result = message.role == Role::ToolResult;
    const bool opens = result || index == 0 || speaker(messages[index - 1].role) != name;
    const bool closes = result || index + 1 == messages.size() ||
                        speaker(messages[index + 1].role) != name;
    const bool chatml = style.format == Format::ChatML;
    const auto start = output.size();
    if (opens) {
        output.append(chatml ? "<|im_start|>" : "<");
        output.append(name);
        output.append(chatml ? "\n" : ">");
    }
    const auto body_start = output.size();
    write_body(output, message);
    const auto body_end = output.size();
    if (closes) {
        if (chatml) {
            output.append("<|im_end|>\n");
        } else {
            output.append("</");
            output.append(name);
            output.append(">\n");
        }
    }

    // Views are taken only after all appends, which may reallocate the buffer.
    const std::string_view bytes = output;
    std::size_t tokens = 0;
    if (message.role == Role::ImagePlaceholder) {
        tokens = message.image_tokens;
        if ((opens && !add_tokens(tokens, style.count(bytes.substr(start, body_start - start)))) ||
            (closes && !add_tokens(tokens, style.count(bytes.substr(body_end))))) {
            return std::nullopt;
        }
    } else {
        tokens = style.count(bytes.substr(start));
    }
    return RenderedMessage{message, start, output.size() - start, tokens, opens && name == "user"};
}

Prompt Renderer::render(History history, ChatTemplate style) & {
    if (!history.status()) {
        return Prompt(history.status());
    }
    if (!style.count || (style.format != Format::ChatML && style.format != Format::RoleTags)) {
        return Prompt({Error::InvalidOptions});
    }
    const auto source = history.messages();
    messages_.clear();
    messages_.reserve(source.size());
    text_.clear();
    std::size_t total = 0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        auto part = detail::append_message(text_, source, i, style);
        if (!part || !add_tokens(total, part->tokens)) {
            return Prompt({Error::TokenOverflow, i});
        }
        messages_.push_back(*part);
    }
    return Prompt(style, text_, messages_, total);
}

} // namespace chat_norm
