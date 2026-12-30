#include "test.hpp"

int main() {
  using T = fim::SpanType;
  constexpr std::string_view source =
      "async def outer(\n    x: dict[str, int]\n) -> int: # header\n"
      "    \"\"\"doc #\ndef fake():\n    pass\"\"\"\n"
      "    def inner(v):\n"
      "        if v:\n"
      "            return v['#']\n"
      "        return 0\n"
      "    return inner(x)  # done\n"
      "def next_one(): return 1; x = 3\n"
      "answer: int = 4\n";
  fim::SingleFileGenerator file({"lib.py", source});
  const auto& map = file.boundary_map();
  CHECK(test::count(map, T::FunctionHeader) == 3);
  CHECK(test::count(map, T::FunctionBody) == 3);
  CHECK(test::count(map, T::Comment) == 2);
  CHECK(test::has(map, T::Comment, "# header"));
  CHECK(test::has(map, T::FunctionHeader, "async def outer(\n    x: dict[str, int]\n) -> int:"));
  CHECK(test::has(map, T::FunctionBody, "        if v:\n            return v['#']\n        return 0\n"));
  CHECK(test::has(map, T::FunctionBody, " return 1; x = 3"));
  CHECK(test::has(map, T::Block, "if v:\n            return v['#']\n"));
  CHECK(test::has(map, T::Statement, "answer: int = 4"));
  CHECK(test::has(map, T::Statement, "return inner(x)"));
  CHECK(test::has(map, T::Statement, "return 1;"));
  CHECK(test::has(map, T::Line, "    \"\"\"doc #\ndef fake():\n    pass\"\"\"\n"));
  const auto begin = source.find("    \"\"\"");
  CHECK(test::has(map, T::FunctionBody, source.substr(begin, source.find("def next_one") - begin)));

  constexpr std::string_view tabs = "def f():\r\n\t# work\r\n\tx = (1 +\r\n\t     2)\r\n\treturn x";
  const auto tab_map = fim::scan_boundaries(tabs, fim::Language::Python);
  CHECK(test::has(tab_map, T::FunctionBody, tabs.substr(tabs.find('\t'))));
  CHECK(test::has(tab_map, T::Statement, "x = (1 +\r\n\t     2)"));
  CHECK(test::has(tab_map, T::Statement, "return x"));
}
