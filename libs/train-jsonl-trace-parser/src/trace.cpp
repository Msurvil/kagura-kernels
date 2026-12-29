#include "train_jsonl/trace.hpp"

#include <array>
#include <initializer_list>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace train_jsonl {
namespace {

using Names = std::initializer_list<std::string_view>;

JsonValue field(JsonValue object, Names names) noexcept {
    for (auto key : names) {
        if (auto value = object.get(key)) return value;
    }
    return {};
}

bool named(JsonValue tag, Names names) noexcept {
    for (auto name : names) {
        if (tag.equals(name)) return true;
    }
    return false;
}

JsonValue type_of(JsonValue v) noexcept {
    return field(v, {"type", "event", "kind"});
}

bool is_call(JsonValue tag) noexcept {
    return named(tag, {"tool_call", "function_call", "tool_use", "tool_request", "custom_tool_call"});
}
bool is_result(JsonValue tag) noexcept {
    return named(tag, {"tool_result", "tool_output", "function_call_output", "custom_tool_call_output"});
}
bool is_reasoning(JsonValue tag) noexcept {
    return named(tag, {"reasoning", "thinking", "reasoning_content", "reasoning_text"});
}

std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    return a > max - b ? max : a + b;
}

std::uint64_t count(JsonValue object, Names keys) noexcept {
    std::uint64_t result = 0;
    field(object, keys).as_uint64(result);
    return result;
}

TokenUsage tokens(JsonValue usage) noexcept {
    TokenUsage result;
    result.input_tokens = count(usage, {"input_tokens", "prompt_tokens", "input"});
    result.output_tokens = count(usage, {"output_tokens", "completion_tokens", "output"});
    if (!usage.get("total_tokens").as_uint64(result.total_tokens))
        result.total_tokens = add(result.input_tokens, result.output_tokens);
    return result;
}

// Text block labels and other metadata inside content arrays are not prose.
std::uint64_t text_chars(JsonValue value) noexcept {
    if (value.kind() != Kind::array) return value.string_chars();
    std::uint64_t chars = 0;
    for (auto part : value) {
        if (part.kind() == Kind::object)
            part = field(part, {"text", "content", "thinking", "output"});
        chars += part.string_chars();
    }
    return chars;
}

class Normalizer {
    SessionTrace& trace;
    std::uint64_t line, base;
    bool& have_id;

    ByteRange range(JsonValue value) const noexcept {
        if (!value) return {};
        return {base + value.offset(), base + value.end_offset()};
    }

    void identify(JsonValue obj, JsonValue tag) {
        if (have_id) return;
        auto id = field(obj, {"session_id", "sessionId", "conversation_id"});
        if (!id && named(tag, {"session_meta", "session"})) id = obj.get("id");
        if (id.kind() == Kind::string) have_id = id.decode(trace.session_id);
        else if (id.kind() == Kind::number) {
            trace.session_id.assign(id.raw());
            have_id = true;
        }
    }

    void usage(JsonValue value, bool cumulative = false) {
        if (value.kind() != Kind::object) return;
        const auto delta = tokens(value);
        trace.usage_events.push_back({line, range(value), delta, cumulative});
        auto& total = trace.usage;
        if (cumulative) {
            total = delta;
            return;
        }
        total.input_tokens = add(total.input_tokens, delta.input_tokens);
        total.output_tokens = add(total.output_tokens, delta.output_tokens);
        total.total_tokens = add(total.total_tokens, delta.total_tokens);
    }

    std::size_t append(EventKind kind, JsonValue source, JsonValue content,
                       std::uint64_t chars, JsonValue id = {}, JsonValue name = {}) {
        const auto index = trace.events.size();
        trace.events.push_back({kind, line, range(source), range(content), range(id), range(name), chars});
        switch (kind) {
        case EventKind::reasoning: trace.reasoning_events.push_back(index); break;
        case EventKind::tool_call: trace.tool_calls.push_back(index); break;
        case EventKind::tool_result: trace.tool_results.push_back(index); break;
        default: trace.turns.push_back(index); break;
        }
        trace.total_chars += chars;
        return index;
    }

    void call(JsonValue obj) {
        auto fn = obj.get("function");
        if (fn.kind() != Kind::object) fn = obj;
        const auto args = field(fn, {"arguments", "input", "args", "parameters"});
        append(EventKind::tool_call, obj, args, args.string_chars(),
               field(obj, {"call_id", "tool_call_id", "id"}), field(fn, {"name", "tool_name", "tool"}));
    }

    void result(JsonValue obj) {
        const auto output = field(obj, {"output", "content", "result", "text"});
        append(EventKind::tool_result, obj, output, text_chars(output),
               field(obj, {"call_id", "tool_call_id", "tool_use_id", "id"}),
               field(obj, {"name", "tool_name", "tool"}));
    }

    void reasoning(JsonValue obj, JsonValue body) {
        append(EventKind::reasoning, obj, body, text_chars(body));
    }

    void block(JsonValue obj, JsonValue tag) {
        if (is_call(tag)) call(obj);
        else if (is_result(tag)) result(obj);
        else if (is_reasoning(tag)) {
            auto body = field(obj, {"thinking", "reasoning", "reasoning_content", "text", "content"});
            if (!body || body.kind() == Kind::null) body = obj.get("summary");
            reasoning(obj, body);
        }
    }

    void message(JsonValue obj, JsonValue tag, JsonValue role) {
        if (!role) role = tag;
        if (named(role, {"tool", "function"}) || is_result(tag)) {
            result(obj);
            return;
        }
        if (is_call(tag) || is_reasoning(tag)) {
            block(obj, tag);
            return;
        }

        const bool user = named(role, {"user", "user_message", "user_prompt", "prompt"});
        const bool assistant = named(role, {"assistant", "assistant_message", "agent_message"});
        const bool system = named(role, {"system", "developer"});
        const bool turn = user || assistant || system;
        const auto body = field(obj, {"content", "text", "prompt", "message", "parts"});
        const auto first_text = trace.text_parts.size();
        std::size_t index = 0;
        if (turn) {
            auto kind = user ? EventKind::user : assistant ? EventKind::assistant : EventKind::system;
            index = append(kind, obj, body, body.kind() == Kind::array ? 0 : body.string_chars());
            if (body.kind() == Kind::string) trace.text_parts.push_back(range(body));
        }
        if (auto thought = field(obj, {"reasoning_content", "reasoning", "thinking"});
            thought && thought.kind() != Kind::null)
            reasoning(obj, thought);
        if (body.kind() == Kind::array) {
            std::uint64_t chars = 0;
            for (auto part : body) {
                const auto type = type_of(part);
                if (type && !named(type, {"text", "input_text", "output_text"})) {
                    block(part, type);
                    continue;
                }
                const auto text = part.kind() == Kind::string ? part : part.get("text");
                if (turn && text.kind() == Kind::string) {
                    trace.text_parts.push_back(range(text));
                    chars += text.string_chars();
                }
            }
            if (turn) {
                trace.events[index].chars = chars;
                trace.total_chars += chars;
            }
        }
        if (turn) {
            trace.events[index].first_text = first_text;
            trace.events[index].text_count = trace.text_parts.size() - first_text;
        }
        if (auto fn = obj.get("function_call"); fn.kind() == Kind::object) call(fn);
        if (auto calls = obj.get("tool_calls"); calls.kind() == Kind::array)
            for (auto fn : calls) if (fn.kind() == Kind::object) call(fn);
        if (auto results = obj.get("tool_results"); results.kind() == Kind::array)
            for (auto item : results) if (item.kind() == Kind::object) result(item);
    }

    void event(JsonValue outer) {
        if (outer.kind() != Kind::object) return;
        auto obj = outer;
        auto tag = type_of(obj);
        identify(obj, tag);
        auto role = obj.get("role");
        auto stats = field(obj, {"usage", "token_usage"});
        // Wrappers can carry the discriminator or usage outside the message.
        for (auto key : {"payload", "data", "message", "tool_call", "tool_result"}) {
            auto nested = obj.get(key);
            if (nested.kind() != Kind::object) continue;
            // Auxiliary data on a complete event must not replace its body.
            if (field(obj, {"content", "text", "prompt", "output", "arguments", "input", "result"})) break;
            obj = nested;
            if (auto inner_tag = type_of(obj); inner_tag && !is_call(tag) && !is_result(tag))
                tag = inner_tag;
            identify(obj, tag);
            if (auto inner_role = obj.get("role")) role = inner_role;
            if (auto inner_stats = field(obj, {"usage", "token_usage"})) stats = inner_stats;
        }
        if (stats) usage(stats);
        else if (named(tag, {"usage", "token_usage", "token_count"})) {
            auto info = obj.get("info");
            if (auto last = info.get("last_token_usage")) usage(last);
            else if (auto total = info.get("total_token_usage")) usage(total, true);
            else usage(obj);
        }
        message(obj, tag, role);
    }

public:
    Normalizer(SessionTrace& target, std::uint64_t number, std::uint64_t offset, bool& id)
        : trace(target), line(number), base(offset), have_id(id) {}

    void record(JsonValue root) {
        trace.records.push_back({line, range(root)});
        event(root);
        auto list = root.kind() == Kind::array ? root : field(root, {"messages", "events"});
        if (list.kind() == Kind::array)
            for (auto item : list) event(item);
    }
};

// Keep spelling, key order and duplicates. Only structural whitespace changes.
void compact(std::ostream& output, std::string_view json) {
    std::size_t start = 0;
    bool quoted = false;
    for (std::size_t i = 0; i < json.size(); ++i) {
        if (json[i] == '"') quoted = !quoted;
        else if (quoted) {
            if (json[i] == '\\') ++i;
        } else if (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n') {
            if (start != i) output << json.substr(start, i - start);
            start = i + 1;
        }
    }
    output << json.substr(start) << '\n';
    if (!output) throw std::ios_base::failure("could not write JSONL record");
}

} // namespace

std::string_view ByteRange::view(std::string_view source) const {
    if (begin > end || end > source.size()) throw std::out_of_range("invalid trace byte range");
    return source.substr(static_cast<std::size_t>(begin), static_cast<std::size_t>(end - begin));
}

Summary SessionTrace::summary() const noexcept {
    return {records.size(), turns.size(), reasoning_events.size(), tool_calls.size(),
            tool_results.size(), parse_warnings.size(), total_chars, usage};
}

std::span<const ByteRange> SessionTrace::turn_text(std::size_t turn) const {
    const auto& event = events.at(turns.at(turn));
    return std::span<const ByteRange>(text_parts).subspan(event.first_text, event.text_count);
}

void SessionTrace::write_jsonl(std::ostream& output, std::string_view original) const {
    for (const auto& record : records) compact(output, record.source.view(original));
}

void SessionTrace::clear() noexcept {
    session_id.clear();
    records.clear();
    events.clear();
    turns.clear();
    text_parts.clear();
    reasoning_events.clear();
    tool_calls.clear();
    tool_results.clear();
    usage_events.clear();
    usage = {};
    total_chars = 0;
    parse_warnings.clear();
}

void TraceParser::reset() noexcept {
    trace_.clear();
    pending_.clear();
    line_number_ = line_offset_ = 0;
    finished_ = have_session_id_ = false;
}

void TraceParser::line(std::string_view text) {
    ++line_number_;
    if (text.find_first_not_of(" \t\r") != std::string_view::npos) {
        if (auto root = json_.parse(text)) {
            Normalizer(trace_, line_number_, line_offset_, have_session_id_).record(root);
            if (output_) compact(*output_, root.raw());
        } else {
            const auto error = json_.error();
            trace_.parse_warnings.push_back({line_number_, line_offset_ + error.offset, error.code});
        }
    }
    line_offset_ += text.size() + 1;
}

void TraceParser::feed(std::string_view chunk) {
    if (finished_) throw std::logic_error("reset the trace parser after finish()");
    while (!chunk.empty()) {
        const auto newline = chunk.find('\n');
        if (newline == std::string_view::npos) {
            pending_.append(chunk);
            return;
        }
        auto part = chunk.substr(0, newline);
        if (pending_.empty()) line(part);
        else {
            pending_.append(part);
            line(pending_);
            pending_.clear();
        }
        chunk.remove_prefix(newline + 1);
    }
}

const SessionTrace& TraceParser::finish() {
    if (!pending_.empty()) {
        line(pending_);
        pending_.clear();
    }
    finished_ = true;
    return trace_;
}

const SessionTrace& TraceParser::parse(std::string_view input) {
    reset();
    feed(input);
    return finish();
}

const SessionTrace& TraceParser::read(std::istream& input) {
    reset();
    std::array<char, 64 * 1024> buffer;
    for (;;) {
        try {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        } catch (const std::ios_base::failure&) {
            // A short final read may throw when failbit exceptions are enabled.
            if (!input.eof() || input.bad()) throw;
        }
        feed({buffer.data(), static_cast<std::size_t>(input.gcount())});
        if (input.bad() || (input.fail() && !input.eof()))
            throw std::ios_base::failure("could not read JSONL input");
        if (input.eof()) return finish();
    }
}

} // namespace train_jsonl
