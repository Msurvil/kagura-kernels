# chat-template-renderer

A standalone MIT-licensed C++20 library for compiling and rendering a sandboxed
Jinja2 subset. It uses only the C++ standard library. A compiled template owns
its AST and can be shared across concurrent renders. Each render starts with
fresh scopes, namespaces and limits.

## Use

Add this repository with `add_subdirectory(chat-template-renderer)` and link
your target with `target_link_libraries(my_app PRIVATE chat_template::renderer)`.

```cpp
#include <chat_template/renderer.hpp>
#include <iostream>

int main() {
    using namespace chat_template;
    const auto prompt = Template::compile(
        "{% for m in messages %}{{ m.role }}: {{ m.content|trim }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}");
    Context context{
        {"messages", Value::Array{
            Value::Object{{"role", "system"}, {"content", "Be brief."}},
            Value::Object{{"role", "user"}, {"content", "Hello!"}}}},
        {"add_generation_prompt", true}
    };
    Limits limits;
    limits.max_output_bytes = 4096;
    std::cout << prompt.render(context, limits);
}
```

Pass message history, tool schemas, generation flags and any other template
variables as context entries. Values support null, bool, signed 64-bit integer,
double, string, array and string-keyed object. Context strings are emitted
literally and never reinterpreted as template source.

## Template behavior

- Text, `{{ output }}`, `{# comments #}` and `{% statements %}` preserve whitespace
  by default. A hyphen just inside either delimiter strips adjacent whitespace.
- Use `if/elif/else/endif`, `for x in items/else/endfor` and `set x = expr`.
  Each iteration gets fresh locals and `loop.index0`, `index`, `first`, `last` and
  `length`. To keep changes across iterations, initialize
  `{% set ns = namespace(found=false) %}` and assign `{% set ns.found = true %}`.
- Expressions include scalar, list and dictionary literals, dot and bracket
  lookups, negative indices, comparisons, `in`, `not in`, `and`, `or`, `not`, `+`,
  `~` and `a if condition else b`. Missing lookups are falsey and print empty.
- Filters and methods include `trim`, `lower`, `upper`, `length`, `tojson`,
  `default`, `startswith`, `endswith` and `split`. Use `default('fallback', true)`
  to replace all falsey values. Case conversion and whitespace checks use ASCII.
  String indexing, iteration and length use UTF-8 code points.
- `tojson` sorts object keys, uses spaces after commas and colons, and escapes
  non-ASCII characters and HTML-sensitive `<`, `>`, `&`, `'`. Plain output has no
  automatic HTML escaping. Use `tojson` for machine-readable tool calls.

## Limits and errors

Only the listed operations are available. Templates have no access to host
functions, files, imports, includes, unbounded loops or recursion. Compilation
caps source at 1 MiB, syntax nodes at 65,536 and nesting at 64.

| Per-render setting | Default | Scope |
| --- | ---: | --- |
| `max_depth` | 64 | Nested blocks, expressions and data traversal, hard ceiling 64 |
| `max_iterations` | 100,000 | All loops combined, including empty bodies |
| `max_output_bytes` | 1,048,576 | Bytes appended to the final prompt |
| `max_work` | 8,388,608 | Operation budget including scans, copies and container creation |

Both `compile` and `render` throw `chat_template::Error` with `code()`, `line()`,
`column()` and `what()`. Locations use one-based lines and byte columns.
A failed render returns no partial prompt. The work budget is a guard against
expensive intermediate values. Callers control input sizes and should also
limit the context data they construct.

## Build and test

Use CMake 3.20+ and a C++20 toolchain with floating-point `std::from_chars`.
For a multi-config generator such as Visual Studio, add `--config Release` to
the build and `-C Release` to CTest. The sanitizer option targets GCC and Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_chat_template

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DCHAT_TEMPLATE_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Measurements

Two local Linux runs with GCC 13.3 and `-O3`. Each number is the median of seven
timed batches after warm-up. The same 231-byte template compiled in **1.803 µs**
and **1.663 µs**. Rendering reuses the AST and prebuilt context, including a
system message, two tool schemas and a generation prompt. One turn is a user
message and an assistant reply.

| Turns | Output bytes | Run 1 µs/render | Run 2 µs/render |
| ---: | ---: | ---: | ---: |
| 2 | 658 | 2.384 | 2.123 |
| 10 | 1,658 | 5.485 | 4.964 |
| 50 | 6,658 | 28.428 | 19.032 |
