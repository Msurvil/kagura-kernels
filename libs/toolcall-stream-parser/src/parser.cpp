// SPDX-License-Identifier: MIT
#include <toolcall_stream_parser/parser.hpp>

#include "detail.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace toolcall {
namespace {

// A prefix length is enough to reconstruct all withheld bytes. Failure links
// move within the marker only. The input cursor never moves backwards.
class Marker {
public:
    explicit Marker(std::string pattern)
        : text_(std::move(pattern)), links_(text_.size()) {
        if (text_.empty()) throw std::invalid_argument("markers cannot be empty");
        for (std::size_t i = 1; i < text_.size(); ++i)
            links_[i] = next(links_[i - 1], text_[i]);
    }

    bool advance(char c) {
        length_ = next(length_, c);
        return length_ == text_.size();
    }

    std::string_view pending() const { return text().substr(0, length_); }
    std::string_view text() const { return text_; }
    void reset() { length_ = 0; }

private:
    std::size_t next(std::size_t n, char c) const {
        while (n && text_[n] != c) n = links_[n - 1];
        return n + (text_[n] == c ? 1u : 0u);
    }

    std::string text_;
    std::vector<std::size_t> links_;
    std::size_t length_ = 0;
};

enum class State { content, reasoning, tool, finished };
enum class Format { unknown, json, xml };

} // namespace

struct Parser::Impl {
    Impl(Callback cb, Markers markers, Delivery mode)
        : emit(std::move(cb)), delivery(mode),
          think_open(std::move(markers.think_open)), think_close(std::move(markers.think_close)),
          tool_open(std::move(markers.tool_open)), tool_close(std::move(markers.tool_close)) {
        if (!emit) throw std::invalid_argument("missing callback");
        if (think_open.text().starts_with(tool_open.text()) ||
            tool_open.text().starts_with(think_open.text()))
            throw std::invalid_argument("opening markers must be prefix-free");
    }

    Callback emit;
    Delivery delivery;
    Marker think_open, think_close, tool_open, tool_close;
    State state = State::content;

    // Keep one in-flight body for exact content recovery. Offsets, never
    // pointers, survive reallocations while the next chunk is appended.
    std::string raw;
    detail::JsonCall json;
    detail::XmlCall xml;
    Format format = Format::unknown;
    bool leading_space = true, failed = false;
    bool recovery_string = false, recovery_escape = false;
    std::size_t processed = 0, sent = 0;
    CallId next_id = 1, id = 0;

    std::string_view pending_text() const {
        if (state == State::reasoning) return think_close.pending();
        const auto a = think_open.pending(), b = tool_open.pending();
        return a.size() >= b.size() ? a : b;
    }

    void delta(std::string_view s) const {
        if (s.empty()) return;
        if (state == State::reasoning) emit(ReasoningDelta{s});
        else emit(ContentDelta{s});
    }

    void read_text(std::string_view& chunk) {
        const auto old = pending_text();
        State next = state;
        std::size_t consumed = 0, held = 0;
        for (char c : chunk) {
            ++consumed;
            if (state == State::reasoning) {
                if (!think_close.advance(c)) continue;
                next = State::content;
                held = think_close.text().size();
            } else {
                const bool think = think_open.advance(c);
                const bool tool = tool_open.advance(c);
                if (!think && !tool) continue;
                if (think && (!tool || think_open.text().size() > tool_open.text().size())) {
                    next = State::reasoning;
                    held = think_open.text().size();
                } else {
                    next = State::tool;
                    held = tool_open.text().size();
                }
            }
            break;
        }
        if (state == next) held = pending_text().size();

        // The old prefix and the newly consumed input are one logical span.
        // Only its suffix can still be (or have completed) a marker.
        const auto release = old.size() + consumed - held;
        delta(old.substr(0, release));
        if (release > old.size()) delta(chunk.substr(0, release - old.size()));
        chunk.remove_prefix(consumed);

        if (state != next) {
            think_open.reset();
            think_close.reset();
            tool_open.reset();
            state = next;
        }
    }

    void publish(std::size_t limit, bool verified = false) {
        if (failed || (!verified && delivery == Delivery::validated)) return;
        const bool is_xml = format == Format::xml;
        if (!(is_xml ? xml.name_ready : json.name_ready)) return;
        if (!id) {
            id = next_id++;
            emit(ToolCallBegin{id, is_xml ? xml.name : json.name});
        }

        std::string_view args;
        if (is_xml) {
            args = xml.args;
        } else if (json.args_begin != std::string::npos) {
            const auto end = std::min(limit, json.args_end);
            args = std::string_view(raw).substr(json.args_begin, end - json.args_begin);
        }
        if (sent < args.size()) {
            emit(ToolCallArgsDelta{id, args.substr(sent)});
            sent = args.size();
        }
    }

    void fail(std::size_t limit, bool quoted = false) {
        // Send the same accepted prefix even if the error and the prefix
        // arrived together in a single feed.
        publish(limit);
        failed = true;
        recovery_string = quoted;
    }

    void recover(WarningCode code, std::string_view message) const {
        emit(ParseWarning{code, id, message});
        emit(ContentDelta{tool_open.text()});
        if (!raw.empty()) emit(ContentDelta{raw});
    }

    void close_tool() {
        if (!failed && format == Format::xml && !xml.finish()) fail(processed);
        if (failed || format == Format::unknown) {
            if (format == Format::xml)
                recover(WarningCode::malformed_xml, "malformed XML tool call");
            else
                recover(WarningCode::malformed_json, "malformed JSON tool call");
        } else {
            publish(processed, true);
            emit(ToolCallEnd{id});
        }

        state = State::content;
        tool_close.reset();
        raw.clear();
        json = {};
        xml = {};
        format = Format::unknown;
        leading_space = true;
        failed = false;
        recovery_string = recovery_escape = false;
        processed = sent = 0;
        id = 0;
    }

    // Even after an error, a quoted delimiter belongs to the payload.
    bool skip_quoted_byte(char c) {
        if (recovery_string) {
            if (recovery_escape) recovery_escape = false;
            else if (c == '\\') recovery_escape = true;
            else if (c == '"') recovery_string = false;
            return true;
        }
        if (c == '"' && tool_close.pending().empty() && tool_close.text().front() != '"') {
            recovery_string = true;
            return true;
        }
        return false;
    }

    void tool_byte(char c) {
        raw += c;
        const auto pos = raw.size() - 1;
        if (leading_space && !detail::space(c)) {
            leading_space = false;
            if (c == '{') {
                // Leading whitespace may itself prefix a custom closing tag.
                tool_close.reset();
                format = Format::json;
            }
        }

        // A JSON byte belongs to the grammar until the root closes or the
        // grammar rejects it. In particular, quoted markers never reach the
        // closing matcher. A premature '<' can itself start the recovery tag.
        if (!failed && format == Format::json && !json.complete()) {
            const bool quoted = json.in_string();
            if (json.accept(c, pos)) {
                processed = raw.size();
                return;
            }
            fail(pos, quoted);
        }

        if (failed && format != Format::xml && skip_quoted_byte(c)) return;

        if (tool_close.advance(c)) {
            close_tool();
            return;
        }

        // XML and trailing whitespace share a prefix with the closing tag.
        // Pass only bytes ruled out by the matcher to the body reader.
        const auto safe = raw.size() - tool_close.pending().size();
        while (!failed && processed < safe) {
            const char byte = raw[processed++];
            if (format == Format::unknown) {
                if (detail::space(byte)) continue;
                if (byte != '<') {
                    fail(processed - 1, byte == '"');
                    break;
                }
                format = Format::xml;
            }
            if (format == Format::xml) {
                if (!xml.accept(byte)) fail(processed - 1);
            } else if (!detail::space(byte)) {
                fail(processed - 1, byte == '"');
            }
        }
    }

    void feed(std::string_view chunk) {
        if (state == State::finished) throw std::logic_error("feed after finish");
        while (!chunk.empty()) {
            if (state != State::tool) {
                read_text(chunk);
            } else {
                tool_byte(chunk.front());
                chunk.remove_prefix(1);
            }
        }
        if (state == State::tool) publish(raw.size());
    }

    void finish() {
        if (state == State::finished) return;
        if (state == State::tool) {
            recover(WarningCode::unclosed_tool, "unclosed tool call");
        } else {
            delta(pending_text());
            if (state == State::reasoning)
                emit(ParseWarning{WarningCode::unclosed_think, 0, "unclosed reasoning block"});
        }
        state = State::finished;
    }
};

Parser::Parser(Callback callback, Markers markers, Delivery delivery)
    : impl_(std::make_unique<Impl>(std::move(callback), std::move(markers), delivery)) {}

Parser::~Parser() = default;
void Parser::feed(std::string_view chunk) { impl_->feed(chunk); }
void Parser::finish() { impl_->finish(); }

} // namespace toolcall
