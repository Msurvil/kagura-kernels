#include "tecm/code_grader.hpp"

#include <cctype>
#include <sstream>
#include <string>
#include <vector>

namespace tecm {
namespace {

std::string trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) return {};
  const auto last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

std::vector<std::string> tokens(std::string_view text) {
  std::istringstream stream{std::string(text)};
  std::vector<std::string> result;
  std::string token;
  while (stream >> token) result.push_back(std::move(token));
  return result;
}

}  // namespace

bool outputs_equal(std::string_view expected, std::string_view actual,
                   OutputComparisonMode mode) {
  if (mode == OutputComparisonMode::exact) return expected == actual;
  if (mode == OutputComparisonMode::trimmed) return trim(expected) == trim(actual);
  return tokens(expected) == tokens(actual);
}

MultiCaseGrade grade_multi_case(std::string_view response,
                                const std::vector<OutputCase>& cases,
                                OutputComparisonMode mode) {
  MultiCaseGrade result;
  result.total = cases.size();
  result.cases.reserve(cases.size());
  std::size_t offset = 0;
  for (const auto& test_case : cases) {
    std::size_t end = response.find('\n', offset);
    if (end == std::string_view::npos) end = response.size();
    std::string actual(response.substr(offset, end - offset));
    if (end < response.size()) offset = end + 1; else offset = response.size();
    const bool correct = outputs_equal(test_case.expected, actual, mode);
    result.cases.push_back({correct, test_case.expected, std::move(actual)});
    if (correct) ++result.passed;
  }
  bool extra_output = false;
  for (std::size_t i = offset; i < response.size(); ++i) {
    if (!std::isspace(static_cast<unsigned char>(response[i]))) {
      extra_output = true;
      break;
    }
  }
  result.correct = result.passed == result.total && !extra_output;
  return result;
}

}  // namespace tecm
