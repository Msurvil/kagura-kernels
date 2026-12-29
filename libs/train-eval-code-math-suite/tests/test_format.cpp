#include "tecm/format_grader.hpp"
#include <cassert>

int main() {
  tecm::FormatConstraints c;
  c.min_words = 3;
  c.max_lines = 2;
  c.required_sections = {"Summary", "Method"};
  auto good = tecm::grade_format("Summary\nMethod uses three words", c);
  assert(good.correct && good.word_count == 5 && good.line_count == 2);
  auto bad = tecm::grade_format("Summary only", c);
  assert(!bad.correct && bad.missing_sections.size() == 1);
  tecm::FormatConstraints j;
  j.require_valid_json = true;
  j.required_json_keys = {"answer", "score"};
  auto json = tecm::grade_format("{\"answer\": 4, \"score\": true}", j);
  assert(json.correct && json.valid_json);
  auto invalid = tecm::grade_format("{\"answer\":}", j);
  assert(!invalid.correct && !invalid.valid_json);
  auto invalid_number = tecm::grade_format("{\"answer\": 01, \"score\": true}", j);
  assert(!invalid_number.valid_json);
}
