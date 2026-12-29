// SPDX-License-Identifier: MIT
#include "sse_framer/sse_framer.hpp"

#include <charconv>
#include <cstring>
#include <limits>

namespace sse {
namespace {

constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();

class Buffer {
public:
    // Reserve the common two-digit size and CRLF. Only larger JSON chunks
    // need a shift. The fixed [DONE] payload needs one hex digit.
    Buffer(std::span<char> out, Framing framing, std::size_t hex_digits = 2) noexcept
        : out_(out), prefix_(framing == Framing::http_chunked ? hex_digits + 2 : 0),
          pos_(prefix_) {}

    void append(std::string_view s) noexcept {
        if (s.size() > max_size - pos_) {
            overflow_ = true;
            return;
        }
        if (!s.empty() && pos_ + s.size() <= out_.size()) {
            std::memcpy(out_.data() + pos_, s.data(), s.size());
        }
        pos_ += s.size();
    }

    void number(std::uint64_t value) noexcept {
        char digits[std::numeric_limits<std::uint64_t>::digits10 + 1];
        const auto end = std::to_chars(digits, digits + sizeof digits, value).ptr;
        append({digits, static_cast<std::size_t>(end - digits)});
    }

    void string(std::string_view s) noexcept {
        constexpr char hex[] = "0123456789abcdef";
        append("\"");
        std::size_t start = 0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const auto c = static_cast<unsigned char>(s[i]);
            if (c >= 0x20 && c != '"' && c != '\\') {
                continue;
            }
            append(s.substr(start, i - start));
            switch (c) {
                case '"':  append("\\\""); break;
                case '\\': append("\\\\"); break;
                case '\b': append("\\b"); break;
                case '\f': append("\\f"); break;
                case '\n': append("\\n"); break;
                case '\r': append("\\r"); break;
                case '\t': append("\\t"); break;
                default: {
                    const char escape[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                    append({escape, sizeof escape});
                }
            }
            start = i + 1;
        }
        append(s.substr(start));
        append("\"");
    }

    void header(const ChunkInfo& info) noexcept {
        append(R"(data: {"id":)");
        string(info.id);
        append(R"(,"object":"chat.completion.chunk","created":)");
        number(info.created);
        append(R"(,"model":)");
        string(info.model);
    }

    void choice(const ChunkInfo& info) noexcept {
        header(info);
        append(R"(,"choices":[{"index":0,"delta":{)");
    }

    WriteResult end_choice() noexcept {
        append("},\"finish_reason\":null}]}\n\n");
        return result();
    }

    WriteResult result() noexcept {
        if (overflow_) {
            return {WriteError::overflow, 0, 0};
        }
        if (prefix_ != 0) {
            const std::size_t payload = pos_ - prefix_;
            char hex[2 * sizeof(std::size_t)];
            const auto end = std::to_chars(hex, hex + sizeof hex, payload, 16).ptr;
            const auto digits = static_cast<std::size_t>(end - hex);
            if (payload > max_size - digits - 4) {
                return {WriteError::overflow, 0, 0};
            }
            pos_ = payload + digits + 4;
            if (pos_ <= out_.size()) {
                char* const p = out_.data();
                if (prefix_ != digits + 2) {
                    std::memmove(p + digits + 2, p + prefix_, payload);
                }
                std::memcpy(p, hex, digits);
                std::memcpy(p + digits, "\r\n", 2);
                std::memcpy(p + pos_ - 2, "\r\n", 2);
            }
        }
        if (pos_ > out_.size()) {
            return {WriteError::buffer_too_small, 0, pos_};
        }
        return {WriteError::none, pos_, pos_};
    }

private:
    std::span<char> out_;
    std::size_t prefix_;
    std::size_t pos_;
    bool overflow_ = false;
};

} // namespace

WriteResult SseChunkWriter::content(std::span<char> out, const ChunkInfo& info,
                                    std::string_view text) const noexcept {
    Buffer buf(out, framing_);
    buf.choice(info);
    buf.append(R"("content":)");
    buf.string(text);
    return buf.end_choice();
}

WriteResult SseChunkWriter::reasoning(std::span<char> out, const ChunkInfo& info,
                                      std::string_view text) const noexcept {
    Buffer buf(out, framing_);
    buf.choice(info);
    buf.append(R"("reasoning_content":)");
    buf.string(text);
    return buf.end_choice();
}

WriteResult SseChunkWriter::tool_call(std::span<char> out, const ChunkInfo& info,
                                      const ToolCall& call) const noexcept {
    Buffer buf(out, framing_);
    buf.choice(info);
    buf.append(R"("tool_calls":[{"index":)");
    buf.number(call.index);
    if (!call.id.empty()) {
        buf.append(R"(,"id":)");
        buf.string(call.id);
        buf.append(R"(,"type":"function")");
    }
    buf.append(R"(,"function":{)");
    if (!call.name.empty()) {
        buf.append(R"("name":)");
        buf.string(call.name);
        buf.append(",");
    }
    buf.append(R"("arguments":)");
    buf.string(call.arguments);
    buf.append("}}]");
    return buf.end_choice();
}

WriteResult SseChunkWriter::finish(std::span<char> out, const ChunkInfo& info,
                                   std::string_view reason) const noexcept {
    Buffer buf(out, framing_);
    buf.choice(info);
    buf.append(R"(},"finish_reason":)");
    buf.string(reason);
    buf.append("}]}\n\n");
    return buf.result();
}

WriteResult SseChunkWriter::usage(std::span<char> out, const ChunkInfo& info,
                                  Usage counts) const noexcept {
    if (counts.completion_tokens >
        (std::numeric_limits<std::uint64_t>::max)() - counts.prompt_tokens) {
        return {WriteError::overflow, 0, 0};
    }
    Buffer buf(out, framing_);
    buf.header(info);
    buf.append(R"(,"choices":[],"usage":{"prompt_tokens":)");
    buf.number(counts.prompt_tokens);
    buf.append(R"(,"completion_tokens":)");
    buf.number(counts.completion_tokens);
    buf.append(R"(,"total_tokens":)");
    buf.number(counts.prompt_tokens + counts.completion_tokens);
    buf.append("}}\n\n");
    return buf.result();
}

WriteResult SseChunkWriter::done(std::span<char> out) const noexcept {
    Buffer buf(out, framing_, 1);
    buf.append("data: [DONE]\n\n");
    return buf.result();
}

} // namespace sse
