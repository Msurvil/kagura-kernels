#include "tecm/code_grader.hpp"
#include <cassert>

int main() {
  const std::vector<tecm::OutputCase> cases{{"1", "2"}, {"2", "hello world"}, {"3", "7"}};
  auto result = tecm::grade_multi_case("2\nhello   world\n7\n", cases,
                                      tecm::OutputComparisonMode::whitespace_tokens);
  assert(result.correct && result.passed == 3 && result.total == 3);
  assert(tecm::outputs_equal("x\n", " x ", tecm::OutputComparisonMode::trimmed));
  auto partial = tecm::grade_multi_case("2\nwrong\n", cases);
  assert(!partial.correct && partial.passed == 1);
  auto extra = tecm::grade_multi_case("2\nhello world\n7\nextra\n", cases);
  assert(!extra.correct && extra.passed == 3);
}
