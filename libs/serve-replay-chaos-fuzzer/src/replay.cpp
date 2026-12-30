#include "chaos/replay.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <utility>

namespace chaos {
namespace {

[[noreturn]] void invalid_json() {
    throw std::invalid_argument("expected a version 1 chaos script");
}

// A strict reader for the ordered, unescaped ASCII script schema. The only
// quoted number is the seed, to preserve all 64 bits in JSON consumers.
class Reader {
public:
    explicit Reader(std::string_view text) : rest_(text) {}

    bool take(std::string_view literal) {
        skip_space();
        if (!rest_.starts_with(literal)) {
            return false;
        }
        rest_.remove_prefix(literal.size());
        return true;
    }

    void require(std::string_view literal) {
        if (!take(literal)) {
            invalid_json();
        }
    }

    void key(std::string_view label) {
        if (quoted() != label) {
            invalid_json();
        }
        require(":");
    }

    std::string_view quoted() {
        require("\"");
        const auto len = rest_.find('"');
        if (len == std::string_view::npos) {
            invalid_json();
        }
        const auto result = rest_.substr(0, len);
        rest_.remove_prefix(len + 1);
        return result;
    }

    std::uint32_t integer() {
        skip_space();
        return digits<std::uint32_t>(rest_);
    }

    std::uint64_t seed() {
        auto text = quoted();
        const auto value = digits<std::uint64_t>(text);
        if (!text.empty()) {
            invalid_json();
        }
        return value;
    }

    void end() {
        skip_space();
        if (!rest_.empty()) {
            invalid_json();
        }
    }

private:
    std::string_view rest_;

    void skip_space() {
        const auto first = rest_.find_first_not_of(" \r\n\t");
        rest_.remove_prefix(std::min(first, rest_.size()));
    }

    template<class T>
    static T digits(std::string_view& text) {
        if (text.empty()) {
            invalid_json();
        }
        T result{};
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
        const auto count = static_cast<std::size_t>(parsed.ptr - text.data());
        if (parsed.ec != std::errc{} || (count > 1 && text.front() == '0')) {
            invalid_json();
        }
        text.remove_prefix(count);
        return result;
    }
};

Kind parse_kind(std::string_view value) {
    for (int i = 0; i < static_cast<int>(Kind::count); ++i) {
        const auto kind = static_cast<Kind>(i);
        if (name(kind) == value) {
            return kind;
        }
    }
    invalid_json();
}

void append_number(std::string& text, std::uint64_t value) {
    char digits[20];
    const auto result = std::to_chars(digits, digits + sizeof(digits), value);
    text.append(digits, result.ptr);
}

} // namespace

std::string encode_script(const Script& script) {
    validate(script.events, script.injection);
    std::string text = "{\"version\":1,\"seed\":\"";
    append_number(text, script.seed);
    text += "\",\"fault\":\"";
    text += name(script.injection.fault);
    text += "\",\"target\":";
    append_number(text, script.injection.target);
    text += ",\"events\":[";
    bool first = true;
    for (const auto& e : script.events) {
        text += first ? "[" : ",[";
        first = false;
        append_number(text, e.id);
        text += ',';
        append_number(text, e.at);
        text += ',';
        append_number(text, e.tokens);
        text += ",\"";
        text += name(e.kind);
        text += "\",";
        append_number(text, e.read_every);
        text += ',';
        append_number(text, e.trigger);
        text += ',';
        append_number(text, e.mutation);
        text += ']';
    }
    text += "]}";
    return text;
}

Script decode_script(std::string_view json) {
    Reader reader(json);
    reader.require("{");
    reader.key("version");
    if (reader.integer() != 1) {
        invalid_json();
    }
    Script script;
    reader.require(",");
    reader.key("seed");
    script.seed = reader.seed();
    reader.require(",");
    reader.key("fault");
    script.injection.fault = parse_fault(reader.quoted());
    reader.require(",");
    reader.key("target");
    script.injection.target = reader.integer();
    reader.require(",");
    reader.key("events");
    reader.require("[");
    if (!reader.take("]")) {
        do {
            if (script.events.size() == max_requests) {
                throw std::length_error("too many requests");
            }
            reader.require("[");
            Event e;
            e.id = reader.integer();
            reader.require(",");
            e.at = reader.integer();
            reader.require(",");
            e.tokens = reader.integer();
            reader.require(",");
            e.kind = parse_kind(reader.quoted());
            reader.require(",");
            e.read_every = reader.integer();
            reader.require(",");
            e.trigger = reader.integer();
            reader.require(",");
            e.mutation = reader.integer();
            reader.require("]");
            script.events.push_back(e);
        } while (reader.take(","));
        reader.require("]");
    }
    reader.require("}");
    reader.end();
    validate(script.events, script.injection);
    return script;
}

ShrinkResult shrink_seed_event_subset(const Script& input) {
    MockStreamingServer server(input.events.size());
    ShrinkResult result;
    result.before = server.replay(input);
    if (result.before.ok()) {
        throw std::invalid_argument("cannot shrink a passing replay");
    }
    const auto signature = result.before.violations();
    result.after = result.before;
    result.script = input;
    // Pin an automatic injection to the client that actually failed, so a
    // different client's cleanup path cannot substitute for the original.
    if (result.before.injected_client != 0) {
        result.script.injection.target = result.before.injected_client;
    }
    auto& current = result.script.events;
    std::vector<Event> candidate;
    candidate.reserve(current.size());

    // Try removing halves first. If both are needed, partition more finely
    // until every single-event deletion has also been tried.
    std::size_t parts = 2;
    while (current.size() > 1) {
        const auto width = (current.size() + parts - 1) / parts;
        bool reduced = false;
        for (std::size_t start = 0; start < current.size(); start += width) {
            const auto stop = std::min(start + width, current.size());
            candidate.clear();
            candidate.insert(candidate.end(), current.data(), current.data() + start);
            candidate.insert(candidate.end(), current.data() + stop, current.data() + current.size());
            const auto target = result.before.injected_client;
            if (target != 0 && current[start].id <= target && target <= current[stop - 1].id) {
                continue;
            }
            ++result.probes;
            const auto report = server.replay(candidate, result.script.injection);
            if (report.violations() == signature) {
                result.after = report;
                current.swap(candidate);
                parts = 2;
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            if (width == 1) {
                break;
            }
            parts = std::min(current.size(), parts * 2);
        }
    }
    return result;
}

} // namespace chaos
