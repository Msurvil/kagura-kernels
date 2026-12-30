#include "test.hpp"

#include <algorithm>
#include <iterator>

namespace test {

void verify(std::string_view source, fim::Language language, std::uint64_t seed) {
  fim::GeneratorConfig cfg;
  cfg.seed = seed;
  cfg.middle_distribution = fim::MiddleDistribution::Uniform;
  cfg.max_middle_len = 33;
  cfg.syntax_rate = seed % 2 == 0 ? 1.0 : 0.2;
  fim::SingleFileGenerator sampler({"file", source, language}, cfg);
  const auto& map = sampler.boundary_map();
  for (const auto& span : map.spans) {
    CHECK(span.begin < span.end && span.end <= source.size());
    CHECK(std::binary_search(map.cuts.begin(), map.cuts.end(), span.begin));
    CHECK(std::binary_search(map.cuts.begin(), map.cuts.end(), span.end));
  }
  fim::FimSampleView row;
  if (source.empty()) {
    CHECK(!sampler.next(row));
    return;
  }
  for (int i = 0; i < 60; ++i) {
    CHECK(sampler.next(row) && row.reconstructs());
    CHECK(row.source.data() == source.data() && !row.middle.empty());
    CHECK(row.middle.data() == source.data() + row.middle_begin);
    CHECK(std::string(row.prefix) + std::string(row.middle) + std::string(row.suffix) == source);
    CHECK(fim::valid_utf8(row.prefix) && fim::valid_utf8(row.middle) && fim::valid_utf8(row.suffix));
    const auto first = std::lower_bound(map.cuts.begin(), map.cuts.end(), row.middle_begin);
    const auto last = std::lower_bound(map.cuts.begin(), map.cuts.end(), row.middle_end);
    CHECK(*first == row.middle_begin && *last == row.middle_end);
    CHECK(last - first <= 33);
    if (row.span_type != fim::SpanType::MidLine) {
      CHECK(std::any_of(map.spans.begin(), map.spans.end(), [&](fim::Span span) {
        return span.begin == row.middle_begin && span.end == row.middle_end && span.type == row.span_type;
      }));
    }
  }
}

}  // namespace test

int main() {
  constexpr std::string_view atoms[] = {
      "x", "🦊", "α", "文", "\r", "\n", "\r\n", " ", "\t", "(", ")", "{", "}", "[", "]",
      "\\", "'''", "'", "\"", "\x60", "#", "//", "/*", "*/", "=", ";", ":", "=>", ",",
      "fn ", "def ", "async ", "if ", "function ", "r#", "R\"", "/x/", std::string_view("\0", 1)};
  fim::SplitMix64 rng(8362);
  for (auto language : {fim::Language::Cpp, fim::Language::Python, fim::Language::Rust,
                        fim::Language::TypeScript, fim::Language::Unknown}) {
    test::verify({}, language, 1);
    test::verify("🚀", language, 2);
    test::verify("\r\n", language, 3);
    for (int i = 0; i < 250; ++i) {
      std::string text;
      const auto n = rng.uniform(120);
      for (std::size_t j = 0; j < n; ++j) text += atoms[rng.uniform(std::size(atoms))];
      test::verify(text, language, rng.next());
    }
  }
}
