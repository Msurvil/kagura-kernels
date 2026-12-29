// SPDX-License-Identifier: MIT
#include <chat_template/renderer.hpp>

#include <iostream>
#include <limits>
#include <string>
#include <string_view>

namespace {
using namespace chat_template;
using Array = Value::Array;
using Object = Value::Object;

void check(std::string_view actual, std::string_view expected) {
    if (actual != expected)
        throw std::runtime_error("expected [" + std::string(expected) + "] but got [" +
                                 std::string(actual) + "]");
}

void expect(std::string_view source, std::string_view expected, const Context& ctx = {},
            Limits limits = {}) {
    try {
        check(Template::compile(source).render(ctx, limits), expected);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(source) + "\n" + error.what());
    }
}

void reject(std::string_view source, ErrorCode code, std::size_t line = 0, std::size_t column = 0,
            Limits limits = {}, const Context& ctx = {}) {
    try {
        const auto result = Template::compile(source).render(ctx, limits);
        throw std::runtime_error("unexpected success for " + std::string(source.substr(0, 120)));
    } catch (const Error& error) {
        if (error.code() != code || error.line() == 0 || error.column() == 0 ||
            (line && line != error.line()) || (column && column != error.column()))
            throw std::runtime_error("wrong diagnostic for " + std::string(source.substr(0, 120)) +
                                     "\n" + error.what());
    }
}

void prompts() {
    Context ctx{
        {"messages", Array{
            Object{{"role", "system"}, {"content", "Be brief."}},
            Object{{"role", "user"}, {"content", "Two plus two?"}},
            Object{{"role", "assistant"}, {"content", "Four."}},
            Object{{"role", "user"}, {"content", "And plus one?"}}}},
        {"add_generation_prompt", true}};

    const auto chatml = Template::compile(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    const std::string history =
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nTwo plus two?<|im_end|>\n"
        "<|im_start|>assistant\nFour.<|im_end|>\n"
        "<|im_start|>user\nAnd plus one?<|im_end|>\n";
    check(chatml.render(ctx), history + "<|im_start|>assistant\n");
    ctx["add_generation_prompt"] = false;
    check(chatml.render(ctx), history);
    check(chatml.render(), "");

    ctx["bos_token"] = "<|begin_of_text|>";
    ctx["add_generation_prompt"] = true;
    expect(R"tpl({{ bos_token }}
        {%- for message in messages -%}
          {{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}
          {{- message.content | trim }}<|eot_id|>
        {%- endfor -%}
        {%- if add_generation_prompt -%}
          {{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
        {%- endif -%})tpl",
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nTwo plus two?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nFour.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nAnd plus one?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n", ctx);

    const Object schema{{"type", "object"}, {"required", Array{"city"}},
                        {"properties", Object{{"city", Object{{"type", "string"}}}}}};
    const Object tool{{"type", "function"}, {"function", Object{{"name", "weather"},
                                                               {"parameters", schema}}}};
    const Object call{{"name", "weather"}, {"arguments", Object{{"city", "Oslo"}}}};
    ctx["tools"] = Array{tool};
    ctx["messages"] = Array{
        Object{{"role", "system"}, {"content", "Use tools."}},
        Object{{"role", "user"}, {"content", "Weather in Oslo?"}},
        Object{{"role", "assistant"}, {"tool_calls", Array{call}}},
        Object{{"role", "tool"}, {"name", "weather"}, {"content", Object{{"temp", 12}}}},
        Object{{"role", "assistant"}, {"content", "12 C."}},
        Object{{"role", "user"}, {"content", "And Paris?"}}};
    expect(R"tpl({% if tools %}<tools>{{ tools | tojson }}</tools>
{% endif %}{% for m in messages %}{{ m.role }}: {% if m.tool_calls -%}
{% for call in m.tool_calls %}<call>{{ call|tojson }}</call>{% endfor -%}
{% elif m.role == 'tool' %}{{ m.name }}={{ m.content|tojson -}}
{% else %}{{ m.content|trim }}{% endif %}
{% endfor %}{% if add_generation_prompt %}assistant: {% endif %})tpl",
        R"tpl(<tools>[{"function": {"name": "weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"}]</tools>
system: Use tools.
user: Weather in Oslo?
assistant: <call>{"arguments": {"city": "Oslo"}, "name": "weather"}</call>
tool: weather={"temp": 12}
assistant: 12 C.
user: And Paris?
assistant: )tpl", ctx);

    // Context strings stay literal even when they look like template source.
    expect("{{ messages[0].content }}", "{{ 1 + 2 }}{% endfor %}",
           {{"messages", Array{Object{{"content", "{{ 1 + 2 }}{% endfor %}"}}}}});
}

void whitespace() {
    expect("", "");
    expect("plain { text } \n\t", "plain { text } \n\t");
    expect("  \r\n{{- ' x ' -}}\t\n ", " x ");
    expect("a \n {%- if true -%}\n b\t {%- endif -%}\n c", "abc");
    expect("a {{ 'b' }}  c", "a b  c");
    expect(" x \n{# {{ ignored }} {% #}\t y ", " x \n\t y ");
    expect("a\n {#- one -#}  {# two -#}\n b", "ab");
    expect("a\n{%- if false %}b{% else -%} c {%- endif %}\nd", "ac\nd");
    expect("{{ 'a ' }} \t{{- 'b' }}", "a b");
    expect("{{ '}}' ~ '-}}' }}{% set end = '%}' %}{{ end }}", "}}-}}%}");
    expect("{{{'x':{'y':3}}}}", "{'x': {'y': 3}}");
    expect("{{ 'a' }}{# x #}{{ 'b' }}\n", "ab\n");
}

void expressions() {
    expect("{{ [1, 2, 'hi',][-1] }} {{ {'a':1, 'b':2,}.a + 2 }}", "hi 3");
    expect("{{ true }} {{ False }} {{ None }} {{ null }} {{ none }}", "True False None None None");
    expect("{{ 1 + 2.5 }} {{ -3 + 2 }} {{ 2e2 + .5 }} {{ 'a' + 'b' ~ 2 }}", "3.5 -1 200.5 ab2");
    expect("{{ -1.25|tojson }} {{ -[2][0] | tojson }}", "-1.25 -2");
    expect("{{ 4 if false else 2 if 1 <= 2 < 4 else 0 }}", "2");
    expect("{{ not 3 > 4 and 2 >= 1 or false }} {{ 1 != 2 }} {{ 0 == 0.0 }}", "True True True");
    expect("{{ 9007199254740993 > 9007199254740992.0 }} {{ -9223372036854775808 < 0 }}", "True True");
    expect("{{ ('ab' in 'abc') and ('x' not in [1, 'y']) and 'q' in {'q':0} }}", "True");
    expect("{{ [1, {'a': 'b'}] == [1.0, {'a':'b'}] }} {{ [1] + [2] }}", "True [1, 2]");
    expect("{{ '  Hello  '.trim().lower()|upper }}-{{ 'abc'|length }}", "HELLO-3");
    expect("{{ 'ab'.startswith('a') and 'abc'|endswith('bc') }}", "True");
    expect("{{ ' a   b  '.split()[1] }}:{{ 'a--b--'|split('--')|length }}", "b:3");
    expect("{{ missing.x|default('n/a') }} {{ ''|default('y', true) }} {{ 0|default('x') }}", "n/a y 0");
    expect("{{ false and 1 + 'bad' }}-{{ 'ok' or 1+'bad' }}-{{ 3 if true else 2+'x' }}", "False-ok-3");
    expect("{{ 4 < 2 < 2 + 'bad' }} {{ [3][5] }}{{ 'x'[-3]|default('ok') }}", "False ok");
    expect("{{ 'λ🌍'|length }}{{ 'λ🌍'[-1] }}{% for c in 'Åβ' %}{{ c }}{% endfor %}", "2🌍Åβ");
    expect("{% for key in {'b':1,'a':2} %}{{ key }}{% endfor %}{% for z in [] %}x{% else %}Y{% endfor %}",
           "abY");
    expect(R"({{ 'it\'s\n\t\\\x41\u03bb\U0001f30d' }})", "it's\n\t\\Aλ🌍");
}

void namespaces() {
    const auto compiled = Template::compile(
        "{% set ns = namespace(found=false, total=0) %}{% set alias = ns %}"
        "{% set x = 'outer' %}{% for x in xs %}"
        "{% if x == 'tool' %}{% set alias.found = true %}{% endif %}"
        "{% set ns.total = ns.total + 1 %}{{ loop.index0 }}/{{ loop.length }}:"
        "{{ 'F' if loop.first else '-' }}{{ 'L' if loop.last else '-' }} "
        "{% set x = 'inner' %}{% endfor %}{{ ns.found }}-{{ alias.total }}-{{ x }}");
    check(compiled.render({{"xs", Array{"user", "tool", "assistant"}}}), "0/3:F- 1/3:-- 2/3:-L True-3-outer");
    check(compiled.render({{"xs", Array{"user"}}}), "0/1:FL False-1-outer");
    check(compiled.render(), "False-0-outer");
    expect("{% set a = namespace() %}{% set a.self = a %}{% set a.n = 1 %}{{ a.self.n }}", "1");
    expect("{% set n = 0 %}{% for i in [1,2] %}{% set n = n+1 %}{{n}}{% endfor %}{{n}}", "110");
    expect("{% for x in [1,2] %}{% for y in [1] %}{{loop.index}}{% endfor %}{{loop.index}}{% endfor %}",
           "1112");
    expect("{% if true %}{% set x = 42 %}{% endif %}{{ x }}", "42");
}

void json() {
    expect(R"({{ {'z': [true, False, none, 2, 1.5], 'a': 'ok'}|tojson }})",
           R"({"a": "ok", "z": [true, false, null, 2, 1.5]})");
    expect("{{ text|tojson }}", R"json("\"\\\b\f\n\r\t\u0001\u003c\u003e\u0026\u0027/\u00e9\ud83c\udf0d")json",
           {{"text", "\"\\\b\f\n\r\t\x01<>&'/é🌍"}});
    expect("{{ name.tojson() }}", R"("a\u0000b")", {{"name", std::string("a\0b", 3)}});
    expect("{{ {'<k>': 'λ'}|tojson }}", R"({"\u003ck\u003e": "\u03bb"})");
    reject("{{ missing|tojson }}", ErrorCode::type_error);
    reject("{{ x|tojson }}", ErrorCode::value_error, 1, 6, {}, {{"x", "\xf0\x80\x80\x80"}});
    reject("{{ x|tojson }}", ErrorCode::value_error, 1, 6, {}, {{"x", "\xc2"}});
    reject("{{ x|tojson }}", ErrorCode::value_error, 1, 6, {},
           {{"x", std::numeric_limits<double>::infinity()}});
}

void diagnostics() {
    reject("ok\n{{ 1 + }}", ErrorCode::syntax_error, 2, 8);
    reject("ok\r\n  {# x", ErrorCode::syntax_error, 2, 3);
    reject("x\n{%- if a %}\n", ErrorCode::syntax_error, 3, 1);
    reject("{{ 'oops }}", ErrorCode::syntax_error, 1, 4);
    reject("{{ user", ErrorCode::syntax_error, 1, 8);
    reject("{% endif %}", ErrorCode::syntax_error, 1, 4);
    reject("{% if x %}{% endfor %}", ErrorCode::syntax_error, 1, 14);
    reject("{% for x of xs %}{% endfor %}", ErrorCode::syntax_error, 1, 10);
    reject("a\n  {{ 3 + 'a' }}", ErrorCode::type_error, 2, 8);
    reject("{% set x = {} %}\n{% set x.a = 4 %}", ErrorCode::type_error, 2, 1);
    reject("{{ 9223372036854775807 + 1 }}", ErrorCode::value_error);
    reject("{{ -9223372036854775808 + -1 }}", ErrorCode::value_error);
    reject("{{ -(-9223372036854775808) }}", ErrorCode::value_error);
    reject("{{ 1e999 }}", ErrorCode::value_error);
    reject("{{ 1e308 + 1e308 }}", ErrorCode::value_error);
    reject("{{ 'a'.split('') }}", ErrorCode::value_error);
    reject("{{ x|unknown }}", ErrorCode::unsupported, 1, 6);
    reject("{{ user.execute() }}", ErrorCode::unsupported);
    reject("{{ execute() }}", ErrorCode::unsupported);
    reject("{% include 'file' %}", ErrorCode::unsupported);
    for (auto source : {"{{ }}", "{% %}", "{{ a if b }}", "{{ 1 not 2 }}", "{{ (a }}",
                        "{{ + }}", "{{ [1, }}", "{{ {'x' 1} }}", "{{ x|trim(1) }}",
                        "{{ x.startswith() }}", "{% if x %}{% else %}{% else %}{% endif %}",
                        "{% for loop in x %}{% endfor %}", "{% set = 1 %}", "{{ a b }}",
                        "{{ 'bad\\x' }}", "{{ 4e }}", "{% for x in a %}"})
        reject(source, ErrorCode::syntax_error);
}

void limits() {
    reject("{% while true %}x{% endwhile %}", ErrorCode::unsupported, 1, 4);
    reject("{% for x in range(1000000) %}{% endfor %}", ErrorCode::unsupported);
    reject("{% for x in [1,2] %}\n{% for y in [1,2] %}{% endfor %}{% endfor %}",
           ErrorCode::iteration_limit, 2, 1, {.max_iterations = 4});
    expect("{% for i in [1,2,3] %}x{% endfor %}", "xxx", {}, {.max_iterations = 3, .max_output_bytes = 3});
    reject("a\n{{ 'xx' }}", ErrorCode::output_limit, 2, 1, {.max_output_bytes = 3});
    reject("λ", ErrorCode::output_limit, 1, 1, {.max_output_bytes = 1});
    expect("", "", {}, {.max_depth = 0, .max_iterations = 0, .max_output_bytes = 0, .max_work = 0});
    reject("{{ a.b.c }}", ErrorCode::depth_limit, 1, 4, {.max_depth = 2});
    reject("{% if true %}{% if true %}x{% endif %}{% endif %}",
           ErrorCode::depth_limit, 1, 27, {.max_depth = 2});
    reject("{{ x|tojson }}", ErrorCode::depth_limit, 1, 6, {.max_depth = 3},
           {{"x", Array{Value(Array{Value(Array{1})})}}});
    reject("{{ " + std::string(10000, '(') + "1" + std::string(10000, ')') + " }}", ErrorCode::depth_limit);
    std::string blocks, chain, wide;
    for (int i = 0; i < 1000; ++i) {
        blocks += "{% if true %}";
        chain += " + 1";
    }
    for (int i = 0; i < 66000; ++i) wide += "{{1}}";
    reject(blocks, ErrorCode::depth_limit);
    reject("{{1" + chain + "}}", ErrorCode::depth_limit);
    reject(wide, ErrorCode::source_limit);
    reject(std::string(1'048'577, 'x'), ErrorCode::source_limit);
    reject("{% set n=namespace(s='x') %}{% for i in xs %}{% set n.s=n.s+n.s %}{% endfor %}",
           ErrorCode::work_limit, 0, 0, {.max_work = 2048}, {{"xs", Array(50)}});
    reject("{% set n=namespace(a=0) %}{% for i in xs %}{% set n.a=[n.a] %}{% endfor %}",
           ErrorCode::depth_limit, 0, 0, {.max_depth = 9999}, {{"xs", Array(10000)}});
    reject("{% set n=namespace(a=0) %}{% for i in xs %}{% set n.a=[n.a,n.a] %}{% endfor %}"
           "{{ n.a == n.a }}", ErrorCode::work_limit, 0, 0, {.max_work = 10000}, {{"xs", Array(30)}});
    reject("{{ s.split(',')|length }}", ErrorCode::work_limit, 0, 0, {.max_work = 1000},
           {{"s", std::string(200, ',')}});
    reject("{{ needle in hay }}", ErrorCode::work_limit, 0, 0, {.max_work = 10000},
           {{"needle", std::string(500, 'a') + "b"}, {"hay", std::string(2000, 'a')}});
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) return 2;
        const std::string_view suite(argv[1]);
        if (suite == "prompts") prompts();
        else if (suite == "whitespace") whitespace();
        else if (suite == "expressions") expressions();
        else if (suite == "namespaces") namespaces();
        else if (suite == "json") json();
        else if (suite == "diagnostics") diagnostics();
        else if (suite == "limits") limits();
        else return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
