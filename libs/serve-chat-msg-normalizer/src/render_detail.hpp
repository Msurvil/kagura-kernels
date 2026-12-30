#pragma once

#include "chat_norm/render.hpp"

#include <optional>

namespace chat_norm::detail {

// Only the renderer and the summary writer construct prompt fragments.
std::optional<RenderedMessage> append_message(std::string& output,
    std::span<const Message> messages, std::size_t index, ChatTemplate style);

} // namespace chat_norm::detail
