#include "internal.hpp"

#include <atomic>
#include <map>
#include <set>
#include <utility>

namespace serve_json::detail {
namespace {

// The schema tree owns decoded strings. Number spelling is irrelevant for
// annotations, but even ignored annotation values must be well-formed JSON.
struct Json {
    enum Type { object, array, string, number, yes, no, null_value } type;
    std::u32string text;
    std::map<std::u32string, Json, std::less<>> fields;
    std::vector<Json> items;
    explicit Json(Type t) : type(t) {}
    const Json* get(std::u32string_view name) const {
        auto it = fields.find(name);
        return it == fields.end() ? nullptr : &it->second;
    }
    void expect(Type expected) const {
        if (type != expected) throw SchemaError("wrong JSON type for schema keyword");
    }
};

class Reader {
    std::string_view input;
    std::size_t pos{};
    [[noreturn]] void fail() const {
        throw SchemaError("invalid schema JSON at byte " + std::to_string(pos));
    }
    void skip() {
        while (pos < input.size() && space(input[pos])) ++pos;
    }
    bool eat(char c) {
        skip();
        if (pos == input.size() || input[pos] != c) return false;
        ++pos;
        return true;
    }
    std::u32string text() {
        if (!eat('"')) fail();
        Decoder decoder;
        std::u32string result;
        while (pos < input.size()) {
            Index cp = decoder.read(static_cast<unsigned char>(input[pos++]));
            if (cp == dead) fail();
            if (cp == close_quote) return result;
            if (cp != more) result.push_back(cp);
        }
        fail();
    }
    Json parse(unsigned depth) {
        if (depth > 160) throw SchemaError("schema JSON nesting exceeds 160");
        if (eat('{')) {
            Json result(Json::object);
            if (eat('}')) return result;
            do {
                auto key = text();
                if (!eat(':')) fail();
                if (!result.fields.emplace(std::move(key), parse(depth + 1)).second)
                    throw SchemaError("duplicate schema key");
            } while (eat(','));
            if (!eat('}')) fail();
            return result;
        }
        if (eat('[')) {
            Json result(Json::array);
            if (eat(']')) return result;
            do result.items.push_back(parse(depth + 1)); while (eat(','));
            if (!eat(']')) fail();
            return result;
        }
        if (pos == input.size()) fail();
        if (input[pos] == '"') {
            Json result(Json::string);
            result.text = text();
            return result;
        }
        if (input.substr(pos,4) == "true") { pos += 4; return Json(Json::yes); }
        if (input.substr(pos,5) == "false") { pos += 5; return Json(Json::no); }
        if (input.substr(pos,4) == "null") { pos += 4; return Json(Json::null_value); }
        Number n;
        while (pos < input.size() && n.read(static_cast<unsigned char>(input[pos]), false)) ++pos;
        if (!n.complete(false)) fail();
        return Json(Json::number);
    }
public:
    explicit Reader(std::string_view input) : input(input) {}
    Json read() {
        Json root = parse(0);
        skip();
        if (pos != input.size()) fail();
        return root;
    }
};

Kind kind(const Json& spec) {
    Kind result = Kind::any;
    if (auto type = spec.get(U"type")) {
        type->expect(Json::string);
        if (type->text == U"object") result = Kind::object;
        else if (type->text == U"array") result = Kind::array;
        else if (type->text == U"string") result = Kind::string;
        else if (type->text == U"number") result = Kind::number;
        else if (type->text == U"integer") result = Kind::integer;
        else if (type->text == U"boolean") result = Kind::boolean;
        else if (type->text == U"null") result = Kind::null_value;
        else throw SchemaError("unsupported type");
    }
    // The supported enum contains strings only and thus implies string.
    if (result == Kind::any && spec.get(U"enum")) result = Kind::string;
    for (const auto& field : spec.fields) {
        auto& name = field.first;
        if (name == U"type" || name == U"title" || name == U"description" ||
            name == U"$schema" || name == U"$comment" || name == U"default" ||
            name == U"examples" || name == U"$id") continue;
        Kind expected;
        if (name == U"properties" || name == U"additionalProperties" || name == U"required")
            expected = Kind::object;
        else if (name == U"items") expected = Kind::array;
        else if (name == U"pattern" || name == U"enum") expected = Kind::string;
        else throw SchemaError("unsupported schema keyword");
        if (result != Kind::any && result != expected)
            throw SchemaError("keyword incompatible with type");
    }
    return result;
}

void compile_string(const Json& spec, Node& node) {
    const Json* regex = spec.get(U"pattern");
    Machine matcher;
    if (regex) {
        regex->expect(Json::string);
        matcher = pattern(regex->text);
    }
    if (auto words = spec.get(U"enum")) {
        words->expect(Json::array);
        if (words->items.empty()) throw SchemaError("empty enum");
        std::set<std::u32string_view> unique;
        for (const auto& word : words->items) {
            word.expect(Json::string);
            if (!unique.insert(word.text).second) throw SchemaError("duplicate enum element");
            if (regex) {
                Index row = matcher.rows.empty() ? dead : 0;
                for (Index cp : word.text) row = matcher.step(row, cp);
                if (row == dead || matcher.rows[row].final == dead) continue;
            }
            node.machine.insert(word.text, 0, false);
        }
    } else node.machine = std::move(matcher);
    if ((regex || spec.get(U"enum")) && node.machine.rows.empty()) node.need = impossible;
}

class Builder {
    Program& p;

    void object(const Json& spec, Node& node) {
        node.need = 1;
        node.machine.rows.emplace_back();
        if (auto extra = spec.get(U"additionalProperties")) node.extra = add(*extra);
        std::map<std::u32string_view, Index> names;
        if (auto props = spec.get(U"properties")) {
            props->expect(Json::object);
            for (auto& [name, child] : props->fields) names.emplace(name, add(child));
        }
        std::set<std::u32string_view> required;
        if (auto req = spec.get(U"required")) {
            req->expect(Json::array);
            for (const auto& key : req->items) {
                key.expect(Json::string);
                if (!required.insert(key.text).second) throw SchemaError("duplicate required key");
                names.try_emplace(key.text, node.extra);
            }
        }
        if (names.size() > max_properties) throw SchemaError("too many named properties");
        for (auto [name, child] : names) {
            Index id = static_cast<Index>(node.properties.size());
            node.properties.push_back(child);
            node.machine.insert(name, id, true);
            if (required.contains(name)) {
                node.required.add(id);
                node.need = std::max(node.need, p.need(child) + 1);
            }
        }
    }

    Index build(const Json& spec, Kind type) {
        Node node;
        node.kind = type;
        switch (type) {
        case Kind::any:
            if (spec.get(U"properties") || spec.get(U"required") || spec.get(U"additionalProperties"))
                node.object_case = build(spec, Kind::object);
            if (spec.get(U"items")) node.array_case = build(spec, Kind::array);
            if (spec.get(U"pattern")) node.string_case = build(spec, Kind::string);
            if (!node.object_case && !node.array_case && !node.string_case) return 0;
            break;
        case Kind::string: compile_string(spec, node); break;
        case Kind::object: object(spec, node); break;
        case Kind::array:
            node.need = 1;
            if (auto items = spec.get(U"items")) node.extra = add(*items);
            break;
        default: break;
        }
        if (node.need > max_depth) return dead;
        p.nodes.push_back(std::move(node));
        return static_cast<Index>(p.nodes.size() - 1);
    }
public:
    explicit Builder(Program& p) : p(p) {}
    Index add(const Json& spec) {
        if (spec.type == Json::yes) return 0;
        if (spec.type == Json::no) return dead;
        spec.expect(Json::object);
        return build(spec, kind(spec));
    }
};

} // namespace
} // namespace serve_json::detail

namespace serve_json {

Dfa::Dfa(std::shared_ptr<const detail::Program> program) : program_(std::move(program)) {}

Dfa Dfa::compile(std::string_view schema) {
    static std::atomic<std::uint64_t> serial{1};
    auto program = std::make_shared<detail::Program>();
    program->nodes.emplace_back();
    program->root = detail::Builder(*program).add(detail::Reader(schema).read());
    if (program->root == detail::dead) throw SchemaError("no valid value within depth limit");
    program->id = serial.fetch_add(1, std::memory_order_relaxed);
    return Dfa(std::move(program));
}

} // namespace serve_json
