#include "test.hpp"

#include <limits>

int main() {
  constexpr std::string_view text = "a¢水🚀\r\n!";
  CHECK(fim::valid_utf8(text));
  CHECK(fim::valid_utf8({}));
  CHECK(fim::valid_utf8("\xc2\x80\xe0\xa0\x80\xed\x9f\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf"));
  CHECK(fim::is_utf8_boundary(text, 0));
  CHECK(!fim::is_utf8_boundary(text, 2));
  CHECK(fim::is_utf8_boundary(text, text.size()));
  CHECK(!fim::is_utf8_boundary(text, std::numeric_limits<std::size_t>::max()));
  const auto map = fim::scan_boundaries(text, fim::Language::Unknown);
  const std::vector<std::size_t> expected{0, 1, 3, 6, 10, 12, 13};
  CHECK(map.cuts == expected);
  for (std::string_view bad : {"\x80", "\xc0\xaf", "\xc1\x80", "\xc2", "\xc2Z",
         "\xe0\x9f\xbf", "\xed\xa0\x80", "\xed\xbf\xbf", "\xe6\xb0",
         "\xf0\x8f\xbf\xbf", "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xff"}) {
    CHECK(!fim::valid_utf8(bad));
    CHECK(test::invalid([&] { (void)fim::scan_boundaries(bad, fim::Language::Python); }));
    CHECK(test::invalid([&] { fim::SingleFileGenerator g({bad, "ok"}); }));
    CHECK(test::invalid([&] { fim::SingleFileGenerator g({"x.py", bad}); }));
  }
  fim::GeneratorConfig config;
  config.syntax_rate = 0;
  config.middle_len = 1;
  fim::SingleFileGenerator generator({"example.cpp", text}, config);
  std::size_t seen = 0;
  for (int i = 0; i < 500; ++i) {
    fim::FimSampleView row;
    CHECK(generator.next(row));
    CHECK(row.reconstructs());
    CHECK(fim::valid_utf8(row.prefix) && fim::valid_utf8(row.middle) && fim::valid_utf8(row.suffix));
    CHECK(row.middle != "\r" && row.middle != "\n");
    for (std::size_t j = 0; j + 1 < expected.size(); ++j) {
      if (row.middle_begin == expected[j] && row.middle_end == expected[j + 1]) seen |= 1u << j;
    }
  }
  CHECK(seen == 63);
}
