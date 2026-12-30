#include "internal.hpp"

namespace serve_json::detail {
namespace {
constexpr std::string_view literals[] = {"true", "false", "null"};
}

void Runner::finish() noexcept {
    s.cursor_ = {s.depth_ ? Phase::after : Phase::done};
}

bool Runner::begin(unsigned char b) noexcept {
    auto& c = s.cursor_;
    const Node& schema = p.nodes[c.node];
    if (schema.kind == Kind::any && c.node != 0) {
        if (b == '{') c.node = schema.object_case;
        else if (b == '[') c.node = schema.array_case;
        else if (b == '"') c.node = schema.string_case;
        else c.node = 0;
        if (p.need(c.node) > max_depth - s.depth_) return false;
    }
    const Node& node = p.nodes[c.node];
    auto kind = node.kind;
    bool any = kind == Kind::any;
    if (b == '[' || b == '{') {
        bool object = b == '{';
        if ((!any && kind != (object ? Kind::object : Kind::array)) || s.depth_ == max_depth)
            return false;
        auto& frame = s.frames_[s.depth_++];
        frame = {c.node, object};
        if (object) {
            // Mark impossible optional members unavailable before reading
            // any key. Required members fit by construction of node.need.
            for (Index i = 0; i < node.properties.size(); ++i)
                if (p.need(node.properties[i]) > max_depth - s.depth_) frame.seen.add(i);
            c = {Phase::first_key};
        } else c = {Phase::first_item, node.extra};
        return true;
    }
    if (b == '"') {
        if (!any && kind != Kind::string) return false;
        c.phase = Phase::text;
        return true;
    }
    if (b == 't' || b == 'f' || b == 'n') {
        if (!any && kind != (b == 'n' ? Kind::null_value : Kind::boolean)) return false;
        c = {Phase::literal, b == 't' ? 0u : b == 'f' ? 1u : 2u, 1};
        return true;
    }
    if (!any && kind != Kind::number && kind != Kind::integer) return false;
    c.phase = Phase::number;
    return c.number.read(b, kind == Kind::integer);
}

bool Runner::has_key() const noexcept {
    const auto& f = s.frames_[s.depth_ - 1];
    const auto& n = p.nodes[f.node];
    return p.need(n.extra) <= max_depth - s.depth_ ||
           !f.seen.covers(n.machine.rows[0].reachable);
}

bool Runner::close(bool object) noexcept {
    const auto& f = s.frames_[s.depth_ - 1];
    if (f.object != object || !f.seen.covers(p.nodes[f.node].required)) return false;
    --s.depth_;
    finish();
    return true;
}

bool Runner::string_byte(unsigned char b) noexcept {
    auto& c = s.cursor_;
    Index cp = c.decoder.read(b);
    if (cp == dead) return false;
    const Node& node = p.nodes[c.node];
    const Machine& m = node.machine;
    if (c.phase == Phase::text) {
        if (cp == close_quote) {
            if (!m.rows.empty() && m.rows[c.row].final == dead) return false;
            finish();
            return true;
        }
        if (m.rows.empty()) return true;
        if (cp == more) return m.possible(c.row, c.decoder, nullptr);
        c.row = m.step(c.row, cp);
        return c.row != dead;
    }

    auto& f = s.frames_[s.depth_ - 1];
    bool open = p.need(node.extra) <= max_depth - s.depth_;
    if (cp == close_quote) {
        Index key = c.row == dead ? dead : m.rows[c.row].final;
        Index child = node.extra;
        if (key != dead) {
            if (f.seen.has(key)) return false;
            f.seen.add(key);
            child = node.properties[key];
        } else if (!open) return false;
        c = {Phase::colon, child};
        return true;
    }
    if (cp == more) return open || m.possible(c.row, c.decoder, &f.seen);
    c.row = m.step(c.row, cp);
    return open || (c.row != dead && !f.seen.covers(m.rows[c.row].reachable));
}

bool Runner::step(unsigned char b) noexcept {
    auto& c = s.cursor_;
    if (c.phase == Phase::text || c.phase == Phase::name) return string_byte(b);
    if (c.phase == Phase::literal) {
        auto word = literals[c.node];
        if (b != word[c.row]) return false;
        if (++c.row == word.size()) finish();
        return true;
    }
    if (c.phase == Phase::number) {
        bool integer = p.nodes[c.node].kind == Kind::integer;
        if (c.number.read(b, integer)) return true;
        if (!c.number.complete(integer)) return false;
        // The first byte outside a number belongs to the enclosing grammar.
        finish();
    }
    if (space(b)) return true;
    switch (c.phase) {
    case Phase::first_item:
        if (b == ']') return close(false);
        if (p.need(c.node) > max_depth - s.depth_) return false;
        [[fallthrough]];
    case Phase::value: return begin(b);
    case Phase::first_key:
        if (b == '}') return close(true);
        [[fallthrough]];
    case Phase::key: {
        if (b != '"' || !has_key()) return false;
        Index node = s.frames_[s.depth_ - 1].node;
        c = {Phase::name, node, p.nodes[node].machine.rows.empty() ? dead : 0};
        return true;
    }
    case Phase::colon:
        if (b != ':') return false;
        c.phase = Phase::value;
        return true;
    case Phase::after: {
        if (b == ']' || b == '}') return close(b == '}');
        if (b != ',') return false;
        auto& f = s.frames_[s.depth_ - 1];
        if (f.object) {
            if (!has_key()) return false;
            c = {Phase::key};
        } else c = {Phase::value, p.nodes[f.node].extra};
        return true;
    }
    default: return false;
    }
}

bool Runner::consume(std::string_view bytes) noexcept {
    for (unsigned char b : bytes) if (!step(b)) return false;
    return true;
}

} // namespace serve_json::detail

namespace serve_json {

State Dfa::start() const noexcept {
    State s;
    s.owner_ = program_->id;
    s.cursor_.node = program_->root;
    return s;
}

bool Dfa::accepting(const State& state) const noexcept {
    if (state.owner_ != program_->id || state.depth_) return false;
    auto& c = state.cursor_;
    return c.phase == detail::Phase::done ||
           (c.phase == detail::Phase::number &&
            c.number.complete(program_->nodes[c.node].kind == detail::Kind::integer));
}

bool Dfa::accepts(std::string_view json) const noexcept {
    State s = start();
    return detail::Runner{*program_, s}.consume(json) && accepting(s);
}

bool Dfa::advance(State& state, std::string_view bytes) const noexcept {
    if (state.owner_ != program_->id) return false;
    State next = state;
    if (!detail::Runner{*program_, next}.consume(bytes)) return false;
    state = next;
    return true;
}

bool Dfa::advance_byte(State& state, unsigned char byte) const noexcept {
    char c = static_cast<char>(byte);
    return advance(state, {&c, 1});
}

std::bitset<256> Dfa::next_bytes(const State& state) const noexcept {
    std::bitset<256> result;
    if (state.owner_ != program_->id) return result;
    for (unsigned i = 0; i < 256; ++i) {
        State candidate = state;
        result[i] = detail::Runner{*program_, candidate}.step(static_cast<unsigned char>(i));
    }
    return result;
}

} // namespace serve_json
