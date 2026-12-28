// SPDX-License-Identifier: MIT
#include "unicode.hpp"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace structured_json_dfa {
namespace {
using namespace detail;

[[noreturn]] void fail(const char* reason) {
    throw std::invalid_argument(reason);
}

struct Json {
    enum Kind { dict, list, text, count, yes, no, nil } kind = nil;
    std::u32string name, str;
    std::uint64_t number = 0;
    std::vector<Json> children;

    const Json* get(std::u32string_view key) const {
        for (const auto& v : children) if (v.name == key) return &v;
        return nullptr;
    }

    std::uint64_t bound(std::u32string_view key, std::uint64_t fallback) const {
        const auto* v = get(key);
        if (!v) return fallback;
        if (v->kind != count) fail("expected nonnegative integer bound");
        return v->number;
    }

    void check_keys(std::initializer_list<std::u32string_view> allowed) const {
        for (const auto& v : children) {
            if (v.name == U"title" || v.name == U"description" || v.name == U"$comment"
                || v.name == U"$schema") {
                if (v.kind != text) fail("expected string annotation");
            } else if (std::find(allowed.begin(), allowed.end(), v.name) == allowed.end()) {
                fail("unsupported or misplaced schema keyword");
            }
        }
    }
};

// Schema documents need only nonnegative integer number literals. The
// generated machine handles the full JSON number grammar for instances.
class Parser {
    std::string_view rest;

    bool take(char c) {
        if (rest.empty() || rest.front() != c) return false;
        rest.remove_prefix(1);
        return true;
    }

    void skip() {
        while (!rest.empty() && whitespace(static_cast<std::uint8_t>(rest.front())))
            rest.remove_prefix(1);
    }

    std::u32string quoted() {
        if (!take('"')) fail("expected quoted string in schema");
        Decoder decoder{};
        std::u32string result;
        while (!rest.empty()) {
            const auto b = static_cast<std::uint8_t>(rest.front());
            rest.remove_prefix(1);
            switch (decode(decoder, b)) {
            case Result::scalar: result.push_back(decoder.partial); break;
            case Result::more: break;
            case Result::close: return result;
            case Result::error: fail("invalid escape or UTF-8 in schema");
            }
        }
        fail("unterminated schema string");
    }

    void parse(Json& out, unsigned depth) {
        if (depth > 128) fail("schema document too deeply nested");
        skip();
        if (rest.empty()) fail("truncated schema");
        if (rest.front() == '{' || rest.front() == '[') {
            const bool dict = rest.front() == '{';
            rest.remove_prefix(1);
            out.kind = dict ? Json::dict : Json::list;
            const char end = dict ? '}' : ']';
            skip();
            if (take(end)) return;
            std::set<std::u32string> names;
            do {
                Json& child = out.children.emplace_back();
                if (dict) {
                    skip();
                    child.name = quoted();
                    if (!names.insert(child.name).second) fail("duplicate schema key");
                    skip();
                    if (!take(':')) fail("missing schema colon");
                }
                parse(child, depth + 1);
                skip();
                if (take(end)) return;
            } while (take(','));
            fail("expected comma or end of container in schema");
        }
        if (rest.front() == '"') {
            out.kind = Json::text;
            out.str = quoted();
        } else if (rest.front() >= '0' && rest.front() <= '9') {
            out.kind = Json::count;
            if (take('0')) return;
            while (!rest.empty() && rest.front() >= '0' && rest.front() <= '9') {
                const auto digit = static_cast<unsigned>(rest.front() - '0');
                if (out.number > (unlimited - digit) / 10) fail("integer bound overflow");
                out.number = out.number * 10 + digit;
                rest.remove_prefix(1);
            }
        } else if (rest.starts_with("false")) {
            rest.remove_prefix(5);
            out.kind = Json::no;
        } else if (rest.starts_with("true")) {
            rest.remove_prefix(4);
            out.kind = Json::yes;
        } else if (rest.starts_with("null")) {
            rest.remove_prefix(4);
            out.kind = Json::nil;
        } else {
            fail("invalid schema value or unsupported numeric bound");
        }
    }

public:
    explicit Parser(std::string_view input) : rest(input) {}
    Json document() {
        Json root;
        parse(root, 0);
        skip();
        if (!rest.empty()) fail("trailing data in schema");
        return root;
    }
};

struct Options {
    unsigned types = 0;
    const Json* obj = nullptr;
    const Json* arr = nullptr;
    bool unrestricted_alphabet = false;
    std::uint64_t min_length = 0, max_length = unlimited;
    std::map<std::u32string, unsigned> words;
};

Options alternatives(const Json& schema);

Options combine(const Json& branches, bool exclusive) {
    if (branches.kind != Json::list || branches.children.empty())
        fail("union requires a nonempty array");
    Options result;
    unsigned repeated = 0;
    for (const auto& branch : branches.children) {
        const auto next = alternatives(branch);
        const unsigned overlap = result.types & next.types;
        if (overlap & (object | array)) fail("multiple object or array branches in union");
        if ((overlap & string) && (result.unrestricted_alphabet || next.unrestricted_alphabet))
            fail("multiple string branches require finite enums");
        if (next.obj) result.obj = next.obj;
        if (next.arr) result.arr = next.arr;
        if (next.unrestricted_alphabet) {
            result.unrestricted_alphabet = true;
            result.min_length = next.min_length;
            result.max_length = next.max_length;
        }
        for (const auto& entry : next.words) ++result.words[entry.first];
        repeated |= overlap;
        result.types |= next.types;
    }
    if (exclusive) {
        // Integer and fractional/exponent spellings are separate classes.
        result.types &= ~(repeated & ~static_cast<unsigned>(string));
        std::erase_if(result.words, [](const auto& entry) { return entry.second > 1; });
        if (!result.unrestricted_alphabet && result.words.empty())
            result.types &= ~static_cast<unsigned>(string);
    }
    if (!result.types) fail("union accepts no values");
    return result;
}

Options alternatives(const Json& schema) {
    if (schema.kind != Json::dict) fail("schema must be an object");
    if (const auto* one = schema.get(U"oneOf")) {
        schema.check_keys({U"oneOf"});
        return combine(*one, true);
    }
    if (const auto* any = schema.get(U"anyOf")) {
        schema.check_keys({U"anyOf"});
        return combine(*any, false);
    }
    Options result;
    const auto* type = schema.get(U"type");
    const auto* values = schema.get(U"enum");
    if ((!type && !values) || (type && type->kind != Json::text))
        fail("expected schema type");
    const std::u32string_view name = type ? std::u32string_view(type->str) : U"string";
    if (name == U"object") {
        schema.check_keys({U"type", U"properties", U"required", U"additionalProperties"});
        result.types = object;
        result.obj = &schema;
    } else if (name == U"array") {
        schema.check_keys({U"type", U"items", U"minItems", U"maxItems"});
        result.types = array;
        result.arr = &schema;
    } else if (name == U"string") {
        schema.check_keys({U"type", U"enum", U"minLength", U"maxLength"});
        result.types = string;
        const auto lo = schema.bound(U"minLength", 0);
        const auto hi = schema.bound(U"maxLength", unlimited);
        if (lo > hi) fail("invalid string length range");
        if (values) {
            if (values->kind != Json::list) fail("expected array for enum");
            std::set<std::u32string> seen;
            for (const auto& v : values->children) {
                if (v.kind != Json::text || !seen.insert(v.str).second)
                    fail("expected distinct strings in enum");
                if (v.str.size() >= lo && v.str.size() <= hi) result.words.emplace(v.str, 1);
            }
            if (result.words.empty()) fail("no enum values satisfy length bounds");
        } else {
            result.unrestricted_alphabet = true;
            result.min_length = lo;
            result.max_length = hi;
        }
    } else {
        schema.check_keys({U"type"});
        if (name == U"integer") result.types = integer;
        else if (name == U"number") result.types = integer | real;
        else if (name == U"boolean") result.types = boolean;
        else if (name == U"null") result.types = null;
        else fail("unsupported schema type");
    }
    return result;
}

class Compiler {
    Program program;

    Id new_match() {
        if (program.matches.size() >= none) fail("too many string trie nodes");
        program.matches.emplace_back();
        return static_cast<Id>(program.matches.size() - 1);
    }

    void add_word(Id pos, std::u32string_view word, Id terminal) {
        const auto bit = std::uint64_t{1} << terminal;
        program.matches[pos].candidates |= bit;
        for (char32_t scalar : word) {
            auto& edges = program.matches[pos].edges;
            auto it = std::lower_bound(edges.begin(), edges.end(), scalar,
                [](const Match::Edge& edge, char32_t c) { return edge.scalar < c; });
            if (it == edges.end() || it->scalar != scalar) {
                const auto offset = it - edges.begin();
                const Id next = new_match(); // may move the parent
                auto& target = program.matches[pos].edges;
                target.insert(target.begin() + offset, {scalar, next});
                pos = next;
            } else {
                pos = it->child;
            }
            program.matches[pos].candidates |= bit;
        }
        program.matches[pos].terminal = terminal;
    }

    void compile_object(Node& node, const Json& obj, Id self, unsigned depth) {
        const auto* props = obj.get(U"properties");
        const auto* req = obj.get(U"required");
        const auto* extra = obj.get(U"additionalProperties");
        if (extra && extra->kind != Json::no) fail("only closed objects supported");
        if (props && (props->kind != Json::dict || props->children.size() > max_properties))
            fail("properties must be an object with at most 64 entries");
        node.keys = new_match();
        std::map<std::u32string, Id> names;
        if (props) {
            for (const auto& prop : props->children) {
                const Id index = static_cast<Id>(node.properties.size());
                names.emplace(prop.name, index);
                add_word(node.keys, prop.name, index);
                node.properties.push_back(compile_node(prop, self, false, depth + 1));
            }
        }
        if (req) {
            if (req->kind != Json::list) fail("required must be an array");
            for (const auto& key : req->children) {
                const auto it = names.find(key.str);
                if (key.kind != Json::text || it == names.end()) fail("unknown required key");
                const auto bit = std::uint64_t{1} << it->second;
                if (node.required & bit) fail("duplicate required key");
                node.required |= bit;
            }
        }
    }

    Id compile_node(const Json& schema, Id parent, bool in_array, unsigned depth) {
        const auto options = alternatives(schema);
        if ((options.obj || options.arr) && depth >= max_depth)
            fail("instance nesting exceeds the state stack");
        if (program.nodes.size() >= none) fail("too many schema nodes");
        const Id self = static_cast<Id>(program.nodes.size());
        program.nodes.emplace_back();
        Node node;
        node.parent = parent;
        node.in_array = in_array;
        node.types = options.types;
        if (options.obj) compile_object(node, *options.obj, self, depth);
        if (options.arr) {
            const Json& arr = *options.arr;
            const auto* items = arr.get(U"items");
            if (!items) fail("array missing items");
            node.min_items = arr.bound(U"minItems", 0);
            node.max_items = arr.bound(U"maxItems", unlimited);
            if (node.min_items > node.max_items) fail("invalid array length range");
            node.items = compile_node(*items, self, true, depth + 1);
        }
        node.min_length = options.min_length;
        node.max_length = options.max_length;
        if (!options.words.empty()) {
            node.strings = new_match();
            for (const auto& entry : options.words) add_word(node.strings, entry.first, 0);
        }
        program.nodes[self] = std::move(node);
        return self;
    }

public:
    std::unique_ptr<const Program> build(const Json& root) {
        compile_node(root, none, false, 0);
        return std::make_unique<Program>(std::move(program));
    }
};

} // namespace

Schema Schema::compile(std::string_view json) {
    return Schema(Compiler{}.build(Parser(json).document()));
}

Schema::Schema(std::unique_ptr<const detail::Program> program) : program_(std::move(program)) {}
Schema::Schema(Schema&&) noexcept = default;
Schema& Schema::operator=(Schema&&) noexcept = default;
Schema::~Schema() = default;

ConstraintState Schema::initial_state() const noexcept {
    ConstraintState s{};
    s.program_ = program_.get();
    s.phase_ = detail::Phase::value;
    return s;
}

} // namespace structured_json_dfa
