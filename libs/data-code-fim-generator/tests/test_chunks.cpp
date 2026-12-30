#include "test.hpp"

#include <limits>

int main() {
  using L = fim::Language;
  constexpr std::string_view text = "one\r\ntwo\nφ();g();h();\nend";
  const auto map = fim::scan_boundaries(text, L::Cpp);
  const auto chunks = fim::chunk_source(map, 9);
  CHECK(chunks.size() == 3);
  CHECK(chunks[0] == "one\r\ntwo\n");
  CHECK(chunks[1] == "φ();g();");
  CHECK(chunks[2] == "h();\nend");
  CHECK(fim::chunk_source(map, std::numeric_limits<std::size_t>::max()).front() == text);
  CHECK(fim::chunk_source(fim::scan_boundaries({}, L::Python), 4).empty());
  CHECK(test::invalid([&] { (void)fim::chunk_source(map, 0); }));
  CHECK(test::invalid([&] { (void)fim::chunk_source(map, 1); }));
  constexpr std::string_view pair = "int a() {\r\n  return 1;\r\n}\r\nint b() {\r\n  return 2;\r\n}\r\n";
  const auto functions = fim::chunk_source(fim::scan_boundaries(pair, L::Cpp), 42);
  CHECK(functions.size() == 2);
  CHECK(functions[0] == pair.substr(0, pair.find("int b")));
  CHECK(functions[1] == pair.substr(pair.find("int b")));
  const auto mixed = fim::scan_boundaries("🚀 \r\nמשה字\r🚀😃xé\n", L::Unknown);
  CHECK(test::invalid([&] { (void)fim::chunk_source(mixed, 3); }));
  for (std::size_t budget = 4; budget <= mixed.source.size(); ++budget) {
    std::string joined;
    for (const auto chunk : fim::chunk_source(mixed, budget)) {
      CHECK(chunk.data() == mixed.source.data() + joined.size());
      CHECK(!chunk.empty() && chunk.size() <= budget);
      CHECK(fim::valid_utf8(chunk));
      CHECK(!chunk.ends_with(" \r"));
      joined += chunk;
    }
    CHECK(joined == mixed.source);
  }
}
