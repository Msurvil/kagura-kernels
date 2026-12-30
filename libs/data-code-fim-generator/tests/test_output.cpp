#include "test.hpp"

#include <iomanip>
#include <sstream>

int main() {
  const std::string text("a\0\x01\b\f\r\n\t\"\\ñ", 12);
  fim::FimSampleView row{"d\".py", text, "lib\n", std::string_view(text).substr(0, 3),
                         std::string_view(text).substr(3, 7), std::string_view(text).substr(10),
                         fim::Language::Python, fim::SpanType::Comment, fim::FimFormat::PSM, 3, 10, 42};
  CHECK(row.reconstructs());
  std::ostringstream out;
  out << std::hex << std::setw(25) << std::setfill('x');
  fim::write_jsonl(out, row);
  const std::string expected =
      "{\"path\":\"d\\\".py\",\"language\":\"python\",\"format\":\"PSM\","
      "\"span_type\":\"comment\",\"sample_id\":42,\"middle_begin\":3,\"middle_end\":10,"
      "\"context\":\"lib\\n\",\"prefix\":\"a\\u0000\\u0001\","
      "\"middle\":\"\\b\\f\\r\\n\\t\\\"\\\\\",\"suffix\":\"ñ\"}\n";
  CHECK(out.str() == expected);
  CHECK(out.width() == 25);
  row.source = "abcdef";
  row.prefix = "ab";
  row.middle = "cde";
  row.suffix = "f";
  row.middle_begin = 2;
  row.middle_end = 5;
  CHECK(row.reconstructs());
  std::ostringstream raw;
  fim::GenerationStats stats;
  fim::write_raw(raw, row);
  stats.observe(row);
  row.format = fim::FimFormat::SPM;
  fim::write_raw(raw, row);
  CHECK(raw.str() == "<fim_prefix>lib\nab<fim_suffix>f<fim_middle>cde<fim_end>\n"
                     "<fim_suffix>f<fim_prefix>lib\nab<fim_middle>cde<fim_end>\n");
  row.middle = "cd";
  CHECK(!row.reconstructs());
  row.middle_end = 4;
  row.suffix = "ef";
  stats.observe(row);
  std::ostringstream json;
  json << std::hex << std::showbase;
  stats.write_json(json);
  CHECK(json.str().starts_with("{\"samples\":2,\"psm\":1,\"spm\":1,\"source_bytes\":12,"
                               "\"context_bytes\":8,\"span_types\":{"));
  CHECK(json.str().find("\"comment\":{\"samples\":2,\"middle_bytes\":5,"
                        "\"min_bytes\":2,\"max_bytes\":3}") != std::string::npos);
  CHECK(json.str().ends_with("\"mid_line\":{\"samples\":0,\"middle_bytes\":0,"
                             "\"min_bytes\":0,\"max_bytes\":0}}}"));
}
