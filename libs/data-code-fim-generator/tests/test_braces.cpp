#include "test.hpp"

int main() {
  using T = fim::SpanType;
  using L = fim::Language;
  constexpr std::string_view cpp =
      "#include <string>\r\n"
      "int sum(\n  int n) noexcept {\n"
      "  auto s = R\"tag(\"; } // )tag\";\n"
      "  char c = '}'; /* };\n fake() { */\n"
      "  for (int j=0; j<n; ++j) { n--; }\n"
      "  if (n) { return 1'000; } // end\r\n"
      "  return 0;\n}\n";
  const auto c = fim::scan_boundaries(cpp, L::Cpp);
  CHECK(test::count(c, T::FunctionHeader) == 1);
  CHECK(test::count(c, T::Block) == 3);
  CHECK(test::count(c, T::Comment) == 2);
  CHECK(test::has(c, T::Line, "#include <string>\r\n"));
  CHECK(test::has(c, T::Comment, "/* };\n fake() { */"));
  CHECK(test::has(c, T::Comment, "// end"));
  CHECK(test::has(c, T::FunctionHeader, "int sum(\n  int n) noexcept"));
  CHECK(test::has(c, T::Statement, "return 1'000;"));
  CHECK(test::has(c, T::Block, "{ n--; }"));
  CHECK(!test::has(c, T::Statement, "for (int j=0;"));
  CHECK(test::has(c, T::FunctionBody, cpp.substr(cpp.find('{') + 1, cpp.rfind('}') - cpp.find('{') - 1)));

  constexpr std::string_view rust =
      "pub fn read<'a>(s: &'a str) -> &'a str {\n"
      "  let t = br##\"\" } /*\"##; /* outer /* } */ ok */\n"
      "  if s.is_empty() { return \"🚀\"; }\n  s\n}";
  const auto r = fim::scan_boundaries(rust, L::Rust);
  CHECK(test::count(r, T::FunctionBody) == 1);
  CHECK(test::count(r, T::Comment) == 1);
  CHECK(test::has(r, T::FunctionHeader, "pub fn read<'a>(s: &'a str) -> &'a str"));
  CHECK(test::has(r, T::Comment, "/* outer /* } */ ok */"));
  CHECK(test::has(r, T::Statement, "let t = br##\"\" } /*\"##;"));
  CHECK(test::has(r, T::Block, "{ return \"🚀\"; }"));

  constexpr std::string_view js =
      "export function render(s: string): string {\n"
      "  const pattern = /[}\\/]/g;\n"
      "  return `value: ${s} // }`;\n}\n"
      "const inc = (x: number) => { return x + 1; }; // done";
  const auto t = fim::scan_boundaries(js, L::TypeScript);
  CHECK(test::count(t, T::FunctionBody) == 2);
  CHECK(test::count(t, T::Comment) == 1);
  CHECK(test::has(t, T::FunctionHeader, "export function render(s: string): string"));
  CHECK(test::has(t, T::FunctionHeader, "const inc = (x: number) =>"));
  CHECK(test::has(t, T::FunctionBody, " return x + 1; "));
  CHECK(test::has(t, T::Comment, "// done"));
  CHECK(test::has(fim::scan_boundaries("/* open", L::Cpp), T::Comment, "/* open"));
  const auto object = fim::scan_boundaries("const point = {x: 1, y: 2};", L::TypeScript);
  CHECK(test::has(object, T::Statement, "const point = {x: 1, y: 2};"));
  const auto aggregate = fim::scan_boundaries("int data[] = {1, 2, 3};", L::Cpp);
  CHECK(test::has(aggregate, T::Statement, "int data[] = {1, 2, 3};"));
  CHECK(fim::language_from_path("a.h") == L::Cpp);
  CHECK(fim::language_from_path("a.rs") == L::Rust);
  CHECK(fim::language_from_path("lib/file.jsx") == L::TypeScript);
  CHECK(fim::language_from_path("file.ts") == L::TypeScript);
  CHECK(fim::language_from_path("notes") == L::Unknown);
}
