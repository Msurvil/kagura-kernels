#pragma once

#include "chat_norm/chat_norm.hpp"

#include <cstdio>
#include <cstdlib>

namespace cn = chat_norm;
using cn::Message;
using cn::Role;

namespace test {

inline void require(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(...) ::test::require(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)

inline bool same(const Message& a, const Message& b) {
    return a.role == b.role && a.content == b.content && a.call_id == b.call_id &&
           a.image_tokens == b.image_tokens;
}

inline void verify_offsets(const cn::Prompt& prompt) {
    std::size_t offset = 0;
    std::size_t tokens = 0;
    for (const auto& entry : prompt.messages()) {
        CHECK(entry.offset == offset);
        CHECK(entry.bytes <= prompt.text().size() - offset);
        CHECK(entry.tokens <= prompt.total_tokens() - tokens);
        offset += entry.bytes;
        tokens += entry.tokens;
    }
    CHECK(offset == prompt.text().size());
    CHECK(tokens == prompt.total_tokens());
}

inline std::string_view fragment(const cn::Prompt& prompt, std::size_t index) {
    const auto& entry = prompt.messages()[index];
    return prompt.text().substr(entry.offset, entry.bytes);
}

inline void expect_error(const cn::Prompt& prompt, cn::Error error) {
    CHECK(prompt.status().error == error);
    CHECK(prompt.text().empty());
    CHECK(prompt.messages().empty());
    CHECK(prompt.total_tokens() == 0);
}

} // namespace test
