#include <toolcall/parser.hpp>

#include <bit>
#include <iterator>
#include <limits>
#include <tuple>

namespace toolcall {
namespace {

constexpr bool space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

constexpr unsigned bit(auto mark) noexcept {
    return 1u << static_cast<unsigned>(mark);
}

} // namespace

enum class Parser::Mark : unsigned {
    think, think_end, reasoning, reasoning_end, analysis, analysis_end,
    call, named_call, call_end, json_fence, tool_fence, fence_end,
    function, function_end, parameter, attribute, parameter_end, count
};

bool Parser::reasoning() const noexcept {
    return mode_ == Mode::think || mode_ == Mode::reasoning || mode_ == Mode::analysis;
}

unsigned Parser::marks() const noexcept {
    constexpr auto calls = bit(Mark::call) | bit(Mark::named_call);
    constexpr auto fences = bit(Mark::json_fence) | bit(Mark::tool_fence);
    switch (mode_) {
    case Mode::text:
        return calls | fences | bit(Mark::think) | bit(Mark::reasoning) | bit(Mark::analysis);
    case Mode::think: return bit(Mark::think_end);
    case Mode::reasoning: return bit(Mark::reasoning_end);
    case Mode::analysis: return bit(Mark::analysis_end);
    case Mode::json:
        if (token_ == Token::string) return 0;
        break;
    case Mode::recovery:
        if (recovery_string_) return 0;
        break;
    case Mode::parameter_value:
        return bit(Mark::parameter_end) | bit(Mark::call_end);
    default: break;
    }
    unsigned result = calls | bit(Mark::call_end);
    if (wrapper_ != Wrapper::xml) result |= bit(Mark::fence_end);
    if (wrapper_ == Wrapper::xml) {
        if (mode_ == Mode::body) result |= fences | bit(Mark::function);
        if (mode_ == Mode::recovery || mode_ == Mode::json || mode_ == Mode::payload_end)
            result |= fences;
    }
    if (mode_ == Mode::parameters) {
        result |= bit(Mark::parameter) | bit(Mark::attribute);
        if (function_) result |= bit(Mark::function_end);
    }
    return result;
}

// Each candidate is advanced exactly once per input byte. The only proper
// overlapping tag prefixes are runs of backticks at the start of a fence.
bool Parser::match(char byte) {
    static constexpr std::string_view words[] = {
        "<think>", "</think>", "<reasoning>", "</reasoning>", "<analysis>", "</analysis>",
        "<tool_call>", "<tool_call name=\"", "</tool_call>", "```json", "```tool_call", "```",
        "<function=", "</function>", "<parameter=", "<parameter name=\"", "</parameter>"
    };
    static_assert(std::size(words) == static_cast<unsigned>(Mark::count));
    static_assert(std::size(words) <= std::numeric_limits<unsigned>::digits);
    static_assert([] {
        for (auto word : words)
            if (word.size() > std::tuple_size_v<decltype(prefix_)>) return false;
        return true;
    }());

    unsigned possible = pending_ ? candidates_ : marks();
    candidates_ = 0;
    while (possible != 0) {
        const auto index = static_cast<unsigned>(std::countr_zero(possible));
        possible &= possible - 1;
        auto word = words[index];
        // A fence label is ambiguous until its boundary (e.g. json vs json5).
        if (pending_ == word.size()) {
            if (space(byte) || byte == '{' || byte == '[') {
                pending_ = 0;
                mark(static_cast<Mark>(index));
                return false;
            }
            continue;
        }
        if (word[pending_] != byte) continue;
        if (pending_ + 1 == word.size() && index != static_cast<unsigned>(Mark::json_fence)
            && index != static_cast<unsigned>(Mark::tool_fence)) {
            pending_ = 0;
            mark(static_cast<Mark>(index));
            return true;
        }
        candidates_ |= 1u << index;
    }
    if (candidates_) {
        prefix_[pending_++] = byte;
        return true;
    }
    if (!pending_) return false;

    if (mode_ == Mode::text && byte == '`' && pending_ == 3 && prefix_[0] == '`') {
        ordinary("`");
        candidates_ = bit(Mark::json_fence) | bit(Mark::tool_fence);
        return true;
    }
    const std::string_view rejected(prefix_.data(), pending_);
    pending_ = 0;
    ordinary(rejected);
    // The current byte can independently start another candidate.
    if (byte == '<' || byte == '`') {
        candidates_ = marks() & (byte == '`'
            ? bit(Mark::json_fence) | bit(Mark::tool_fence) | bit(Mark::fence_end)
            : ~(bit(Mark::json_fence) | bit(Mark::tool_fence) | bit(Mark::fence_end)));
        if (candidates_) {
            prefix_[pending_++] = byte;
            return true;
        }
    }
    return false;
}

void Parser::open(Wrapper wrapper) {
    wrapper_ = wrapper;
    mode_ = Mode::body;
    function_ = list_ = has_arguments_ = false;
    length_ = 0;
}

void Parser::mark(Mark tag) {
    switch (tag) {
    case Mark::think: mode_ = Mode::think; break;
    case Mark::reasoning: mode_ = Mode::reasoning; break;
    case Mark::analysis: mode_ = Mode::analysis; break;
    case Mark::think_end:
    case Mark::reasoning_end:
    case Mark::analysis_end:
        mode_ = Mode::text;
        break;
    case Mark::call:
    case Mark::named_call:
        if (mode_ != Mode::text && mode_ != Mode::recovery) fail();
        open(Wrapper::xml);
        if (tag == Mark::named_call) mode_ = Mode::call_name;
        break;
    case Mark::json_fence:
    case Mark::tool_fence:
        if (mode_ == Mode::json || mode_ == Mode::payload_end) fail();
        open(mode_ == Mode::body ? Wrapper::both : Wrapper::fence);
        break;
    case Mark::fence_end:
        if (mode_ != Mode::payload_end && mode_ != Mode::recovery) fail();
        if (wrapper_ == Wrapper::both) {
            if (mode_ != Mode::recovery) mode_ = Mode::wrapper_end;
        } else {
            end_call(true);
            mode_ = Mode::text;
        }
        break;
    case Mark::call_end:
        if (mode_ == Mode::parameters && !function_) {
            argument("}");
        } else if (mode_ != Mode::wrapper_end &&
                   !(mode_ == Mode::payload_end && wrapper_ == Wrapper::xml) &&
                   mode_ != Mode::recovery) {
            fail();
        }
        end_call(true);
        mode_ = Mode::text;
        break;
    case Mark::function:
        function_ = true;
        length_ = 0;
        mode_ = Mode::function_name;
        break;
    case Mark::function_end:
        argument("}");
        mode_ = Mode::wrapper_end;
        break;
    case Mark::parameter:
    case Mark::attribute:
        length_ = 0;
        mode_ = tag == Mark::parameter ? Mode::parameter_name : Mode::parameter_attribute;
        break;
    case Mark::parameter_end:
        argument("\"");
        mode_ = Mode::parameters;
        break;
    case Mark::count: break;
    }
}

void Parser::start_call() {
    active_ = true;
    send(ToolCallStart{++id_, {name_.data(), length_}});
}

void Parser::argument(std::string_view bytes) {
    if (!bytes.empty()) send(ToolArgDelta{id_, bytes});
}

void Parser::flush_fragment() {
    if (fragment_size_) {
        argument({fragment_, fragment_size_});
        fragment_ = nullptr;
        fragment_size_ = 0;
    }
}

void Parser::end_call(bool complete) {
    if (active_) {
        flush_fragment();
        send(ToolCallEnd{id_, complete});
        active_ = false;
    }
}

void Parser::fail(WarningCode code) {
    flush_fragment();
    send(ParseRecoveryWarning{code, offset_});
    end_call(false);
    recovery_quotes_ = mode_ == Mode::json || mode_ == Mode::body ||
                       mode_ == Mode::first_item || mode_ == Mode::next_item ||
                       mode_ == Mode::separator;
    recovery_string_ = false;
    recovery_escape_ = false;
    copying_ = false;
    mode_ = Mode::recovery;
}

void Parser::quoted_text(std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    std::size_t begin = 0;
    for (std::size_t i = 0; i != value.size(); ++i) {
        const auto c = static_cast<unsigned char>(value[i]);
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        argument(value.substr(begin, i - begin));
        if (c < 0x20) {
            const char escaped[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
            argument({escaped, sizeof(escaped)});
        } else {
            argument(c == '"' ? "\\\"" : "\\\\");
        }
        begin = i + 1;
    }
    argument(value.substr(begin));
}

void Parser::tagged_start() {
    if (!active_) {
        start_call();
        argument("{");
        mode_ = Mode::parameters;
    } else {
        argument(has_arguments_ ? ",\"" : "\"");
        has_arguments_ = true;
        quoted_text({name_.data(), length_});
        argument("\":\"");
        mode_ = Mode::parameter_value;
    }
}

void Parser::tagged_name(char byte) {
    const bool attribute = mode_ == Mode::call_name || mode_ == Mode::parameter_attribute;
    if (byte == (attribute ? '"' : '>')) {
        if (!length_) fail();
        else if (attribute) mode_ = Mode::attribute_end;
        else tagged_start();
    } else if (byte == '<' || static_cast<unsigned char>(byte) < 0x20) {
        fail();
    } else if (length_ == max_name_bytes) {
        fail(WarningCode::name_too_long);
    } else {
        name_[length_++] = byte;
    }
}

void Parser::structural(char byte) {
    if (mode_ == Mode::recovery) {
        if (!recovery_quotes_) return;
        if (recovery_escape_) recovery_escape_ = false;
        else if (recovery_string_ && byte == '\\') recovery_escape_ = true;
        else if (byte == '"') recovery_string_ = !recovery_string_;
        return;
    }
    if (mode_ == Mode::function_name || mode_ == Mode::call_name ||
        mode_ == Mode::parameter_name || mode_ == Mode::parameter_attribute) {
        tagged_name(byte);
        return;
    }
    if (space(byte)) return;
    switch (mode_) {
    case Mode::body:
        if (byte == '[') {
            list_ = true;
            mode_ = Mode::first_item;
            return;
        }
        if (byte == '{') return begin_json();
        break;
    case Mode::first_item:
        if (byte == ']') {
            mode_ = Mode::payload_end;
            return;
        }
        [[fallthrough]];
    case Mode::next_item:
        if (byte == '{') return begin_json();
        break;
    case Mode::separator:
        if (byte == ',') {
            mode_ = Mode::next_item;
            return;
        }
        if (byte == ']') {
            mode_ = Mode::payload_end;
            return;
        }
        break;
    case Mode::attribute_end:
        if (byte == '>') return tagged_start();
        break;
    default: break;
    }
    fail();
    recovery_string_ = recovery_quotes_ && byte == '"';
}

void Parser::ordinary(std::string_view bytes) {
    if (mode_ == Mode::text) send(TextDelta{bytes});
    else if (reasoning()) send(ReasoningDelta{bytes});
    else if (mode_ == Mode::parameter_value) quoted_text(bytes);
    else if (mode_ != Mode::recovery) fail();
}

void Parser::feed(std::string_view chunk) {
    if (finished_) return;
    for (std::size_t i = 0; i < chunk.size(); ++i, ++offset_) {
        const char c = chunk[i];
        if ((pending_ || c == '<' || c == '`') && match(c)) continue;
        if (mode_ == Mode::json) {
            const bool quoted = token_ == Token::string;
            const bool escaped = quoted && escape_ == Escape::slash;
            json_byte(chunk.data() + i);
            if (mode_ == Mode::recovery) {
                // An erroneous byte can itself be an opening or closing quote.
                recovery_string_ = quoted != (c == '"' && !escaped);
                recovery_escape_ = quoted && c == '\\' && !escaped;
            }
        } else if (mode_ == Mode::text || reasoning() || mode_ == Mode::parameter_value) {
            const auto begin = i;
            while (i + 1 < chunk.size() && chunk[i + 1] != '<' && chunk[i + 1] != '`') ++i;
            ordinary(chunk.substr(begin, i - begin + 1));
            offset_ += i - begin;
        } else {
            structural(c);
        }
    }
    flush_fragment();
}

void Parser::finish() {
    if (finished_) return;
    finished_ = true;
    if (pending_ && (mode_ == Mode::text || reasoning() || mode_ == Mode::parameter_value))
        ordinary({prefix_.data(), pending_});
    pending_ = 0;
    if (mode_ != Mode::text && mode_ != Mode::recovery) fail(WarningCode::unexpected_eof);
}

void Parser::reset() noexcept {
    offset_ = pending_ = length_ = depth_ = 0;
    id_ = 0;
    mode_ = Mode::text;
    token_ = Token::none;
    finished_ = active_ = copying_ = false;
    fragment_ = nullptr;
    fragment_size_ = 0;
}

} // namespace toolcall
